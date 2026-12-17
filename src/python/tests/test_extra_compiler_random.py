from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import AttributeProto, ModelProto, TensorProto as T, defs, helper

from fnnx.extras.compilers.c import CompileError, HarnessError, compile_onnx
from fnnx.extras.compilers.c.onnx.dtypes import HALF_TYPES

_FLOATS = [T.FLOAT, T.DOUBLE, *sorted(HALF_TYPES)]
_DRAWS = (0.0, 0.25, 0.5, 0.75, math.nextafter(1.0, 0.0))


def _model(
    op: str,
    *,
    shape: tuple[int | str, ...] = (5,),
    source: int = T.FLOAT,
    opset: int = defs.onnx_opset_version(),
    **attrs: int | float,
) -> ModelProto:
    inputs = []
    if op not in {"RandomUniform", "RandomNormal"}:
        inputs.append(helper.make_tensor_value_info("x", source, shape))
    node = helper.make_node(op, [v.name for v in inputs], ["y"])
    node.attribute.extend(helper.make_attribute(k, v) for k, v in attrs.items())
    if not inputs:
        node.attribute.add(name="shape", type=AttributeProto.INTS, ints=shape)
    return helper.make_model(
        helper.make_graph(
            [node], "sampling", inputs, [helper.make_empty_tensor_value_info("y")]
        ),
        opset_imports=[helper.make_opsetid("", opset)],
    )


@pytest.mark.parametrize("dtype", _FLOATS)
@pytest.mark.parametrize("op", ["RandomUniform", "RandomUniformLike"])
def test_half_open_uniform_interval(tmp_path: Path, op: str, dtype: int) -> None:
    model = _model(op, source=T.INT32, dtype=dtype, low=-2.0, high=2.0)
    native = compile_onnx(model, tmp_path).load()
    inputs = {"x": np.arange(5, dtype=np.int32)} if op.endswith("Like") else {}
    output = native.run(inputs, rng=lambda seed, i: _DRAWS[i])["y"]
    storage = helper.tensor_dtype_to_np_dtype(dtype)
    assert output.dtype == storage
    last = np.nextafter(storage.type(2), storage.type(0))
    assert np.all(output.astype(np.float64) < 2)
    np.testing.assert_array_equal(output[:4].astype(np.float64), [-2, -1, 0, 1])
    # For double the generated value need not round up to the endpoint.
    assert output[4] == storage.type(min(-2 + 4 * _DRAWS[4], float(last)))


def test_half_uniform_rounds_inward_at_both_ends(tmp_path: Path) -> None:
    model = _model("RandomUniform", dtype=T.FLOAT16, low=1.0001, high=1.001)
    actual = (
        compile_onnx(model, tmp_path).load().run(rng=lambda seed, i: _DRAWS[i])["y"]
    )
    np.testing.assert_array_equal(actual, np.full(5, 1 + 2**-10, np.float16))


@pytest.mark.parametrize("dtype", _FLOATS)
@pytest.mark.parametrize("op", ["RandomNormal", "RandomNormalLike"])
def test_box_muller_pairs_and_odd_tail(tmp_path: Path, op: str, dtype: int) -> None:
    model = _model(op, source=T.STRING, dtype=dtype, seed=-1.25, scale=0.75, mean=-4.5)
    native = compile_onnx(model, tmp_path).load()
    draws = [0.0, 0.5, 0.125, 0.375, math.nextafter(1.0, 0.0), 0.0]
    calls: list[tuple[float | None, int]] = []

    def uniform(seed: float | None, index: int) -> float:
        calls.append((seed, index))
        return draws[index]

    inputs = (
        {"x": np.array(["unused"] * 5, dtype=object)} if op.endswith("Like") else {}
    )
    actual = native.run(inputs, rng=uniform)["y"]
    assert calls == [(-1.25, i) for i in range(6)]
    r = np.sqrt(-2 * np.log1p(-np.array(draws[::2])))
    theta = 2 * np.pi * np.array(draws[1::2])
    expected = (
        -4.5
        + 0.75 * np.stack((r * np.cos(theta), r * np.sin(theta)), axis=1).ravel()[:5]
    )
    assert actual.dtype == helper.tensor_dtype_to_np_dtype(dtype)
    np.testing.assert_allclose(
        actual.astype(np.float64),
        expected.astype(actual.dtype).astype(np.float64),
        rtol=1e-14,
    )


@pytest.mark.parametrize("shape", [(), (2, 0, 3)])
def test_scalar_and_empty_results(tmp_path: Path, shape: tuple[int, ...]) -> None:
    model = _model("RandomNormal", shape=shape, scale=0.0, mean=3.0)
    actual = compile_onnx(model, tmp_path).load().run(rng=lambda seed, i: 0.0)["y"]
    np.testing.assert_array_equal(actual, np.full(shape, 3.0, np.float32))


@pytest.mark.parametrize(
    "dtype",
    [
        *_FLOATS,
        T.BOOL,
        T.INT8,
        T.INT16,
        T.INT32,
        T.INT64,
        T.UINT8,
        T.UINT16,
        T.UINT32,
        T.UINT64,
    ],
)
def test_bernoulli_values_and_storage(tmp_path: Path, dtype: int) -> None:
    x = np.array([0.0, 0.5, 0.5, 0.75, 1.0], dtype=np.float16)
    model = _model("Bernoulli", source=T.FLOAT16, dtype=dtype)
    out = (
        compile_onnx(model, tmp_path)
        .load()
        .run(x=x, rng=lambda seed, i: _DRAWS[i])["y"]
    )
    assert out.dtype == helper.tensor_dtype_to_np_dtype(dtype)
    np.testing.assert_array_equal(out.astype(np.int64), [0, 1, 0, 0, 1])


def test_bernoulli_runtime_shapes_and_probability_domain(tmp_path: Path) -> None:
    model = _model("Bernoulli", source=T.DOUBLE, shape=("n",))
    native = compile_onnx(model, tmp_path, runtime_dims={"n": 5}).load()
    for n in (1, 5, 3):
        x = np.linspace(0.0, 1.0, n)
        actual = native.run(x=x, rng=lambda seed, i: 0.25)["y"]
        assert actual.dtype == np.float64
        np.testing.assert_array_equal(actual, x > 0.25)
    for invalid in (-0.001, 1.001, math.nan, math.inf):
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=np.array([0.25, invalid]), rng=lambda seed, i: 0.0)


@pytest.mark.parametrize("dtype", _FLOATS)
def test_multinomial_draws_from_unnormalized_logits(tmp_path: Path, dtype: int) -> None:
    model = _model(
        "Multinomial", source=dtype, shape=(2, 4), dtype=T.INT64, sample_size=5
    )
    native = compile_onnx(model, tmp_path).load()
    logits = np.array(
        [[-np.inf, 10000, 10000, -np.inf], [-10000, -np.inf, -10000, -10000]],
        dtype=helper.tensor_dtype_to_np_dtype(dtype),
    )
    actual = native.run(x=logits, rng=lambda seed, i: _DRAWS[i % 5])["y"]
    assert actual.dtype == np.int64
    np.testing.assert_array_equal(actual, [[1, 1, 2, 2, 2], [0, 0, 2, 3, 3]])


def test_multinomial_varying_class_count_and_invalid_logits(tmp_path: Path) -> None:
    model = _model(
        "Multinomial", source=T.DOUBLE, shape=(1, "classes"), sample_size=100
    )
    native = compile_onnx(model, tmp_path, runtime_dims={"classes": 5}).load()
    for weights in ([2, 5, 3], [1], [2, 2, 2, 2, 2]):
        logits = np.log([weights])
        actual = native.run(x=logits, rng=lambda seed, i: (i + 0.5) / 100)["y"]
        assert actual.dtype == np.int32
        counts = np.bincount(actual[0])
        np.testing.assert_array_equal(counts, np.array(weights) * 100 / sum(weights))
    large = np.finfo(np.float64).max
    extreme = native.run(x=np.array([[-large, large, -large]]), rng=lambda seed, i: 0.0)
    np.testing.assert_array_equal(extreme["y"], np.ones((1, 100), np.int32))
    for bad in ([0, math.nan], [0, math.inf], [-math.inf, -math.inf]):
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=np.array([bad]), rng=lambda seed, i: 0.0)


@pytest.mark.parametrize(
    "op", ["RandomNormal", "RandomUniform", "Bernoulli", "Multinomial"]
)
def test_invalid_callback_value_stops_immediately(tmp_path: Path, op: str) -> None:
    native = compile_onnx(_model(op, shape=(2, 2)), tmp_path).load()
    inputs = {} if op.startswith("Random") else {"x": np.full((2, 2), 0.5, np.float32)}
    for bad in (math.nan, math.inf, -1.0, 1.0):
        calls: list[int] = []

        def invalid(seed: float | None, index: int) -> float:
            calls.append(index)
            return bad if index == 1 else 0.5

        with pytest.raises(HarnessError, match="status 1"):
            native.run(inputs, rng=invalid)
        assert calls == [0, 1]


@pytest.mark.parametrize(
    "model",
    [
        _model("RandomNormal", scale=-0.1),
        _model("RandomNormalLike", mean=math.inf),
        _model("RandomNormal", dtype=T.INT32),
        _model("RandomUniform", dtype=T.BFLOAT16, opset=1),
        _model("RandomUniform", low=2.0, high=2.0),
        _model("RandomUniformLike", low=math.nan),
        _model("RandomUniformLike", source=T.INT32),
        _model("RandomUniform", dtype=T.FLOAT16, low=1.0001, high=1.0002),
        _model("RandomUniform", scale=1.0),
        _model("Bernoulli", source=T.INT32),
        _model("Bernoulli", seed=math.inf),
        _model("Multinomial", shape=(2, 0)),
        _model("Multinomial", shape=(2, 4), sample_size=-1),
        _model("Multinomial", shape=(2, 4), dtype=T.FLOAT),
        _model("Multinomial", shape=(4,)),
    ],
)
def test_rejects_malformed_sampling_nodes(tmp_path: Path, model: ModelProto) -> None:
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
