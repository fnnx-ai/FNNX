from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError
from fnnx.extras.compilers.c.onnx.frontend import prepare_model
from fnnx.extras.compilers.c.onnx.loader import load_model


def _model(
    seed: int,
    *,
    dtype: int = TensorProto.FLOAT,
    shape: tuple[int | str, ...] = (2, 19, 23),
    version: int = 22,
    mask: bool = True,
    ratio: bool = True,
) -> ModelProto:
    inputs = [helper.make_tensor_value_info("x", dtype, shape)]
    if ratio:
        inputs.append(helper.make_tensor_value_info("r", dtype, []))
    inputs.append(helper.make_tensor_value_info("t", TensorProto.BOOL, []))
    outputs = [helper.make_tensor_value_info("y", dtype, shape)]
    if mask:
        outputs.append(helper.make_tensor_value_info("m", TensorProto.BOOL, shape))
    node = helper.make_node(
        "Dropout",
        ["x", "r" if ratio else "", "t"],
        [o.name for o in outputs],
        seed=seed,
    )
    return helper.make_model(
        helper.make_graph([node], "seeded", inputs, outputs),
        opset_imports=[helper.make_opsetid("", version)],
    )


@pytest.mark.parametrize(
    ("version", "dtype", "seed"),
    [
        (12, TensorProto.FLOAT, 1),
        (13, TensorProto.DOUBLE, 3543),
        (22, TensorProto.FLOAT, 2**32 - 1),
    ],
)
def test_seeded_masks_reset_and_match_the_reference_across_twists(
    tmp_path: Path, version: int, dtype: int, seed: int
) -> None:
    model = _model(seed, version=version, dtype=dtype, shape=("batch", 257))
    result = compile_onnx(model, tmp_path, runtime_dims={"batch": 6})
    assert result.report["memory"]["arena_bytes"] == 624 * 4
    compiled = result.load()
    reference = ReferenceEvaluator(model)
    rng = np.random.default_rng(591)
    for count, prob, active in (
        (6, 0.37, True),
        (2, 0.21, False),
        (1, 0.0, True),
        (3, 0.975, True),
        (6, 0.37, True),
    ):
        x = rng.normal(size=(count, 257)).astype(helper.tensor_dtype_to_np_dtype(dtype))
        data = {"x": x, "r": np.array(prob, x.dtype), "t": np.array(active)}
        outputs = compiled.run(data)
        expected = reference.run(None, data)
        assert isinstance(expected, list)
        np.testing.assert_array_equal(outputs["m"], expected[1])
        np.testing.assert_array_equal(outputs["y"], expected[0])


def test_interleaved_models_do_not_share_streams(tmp_path: Path) -> None:
    x = np.arange(60, dtype=np.float32).reshape(3, 20)
    models = [
        compile_onnx(
            _model(seed, shape=x.shape, mask=False, ratio=False),
            tmp_path / name,
            prefix=name,
        ).load()
        for name, seed in (("north", 66), ("south", 196))
    ]
    for index in (0, 1, 0, 1, 1):
        output = models[index].run(x=x, t=np.array(True))["y"]
        expected = (
            x
            * (np.random.RandomState((66, 196)[index]).uniform(size=x.shape) >= 0.5)
            * 2
        )
        np.testing.assert_array_equal(output, expected)


def test_each_node_reseeds_a_single_workspace_even_with_all_inputs_constant(
    tmp_path: Path,
) -> None:
    model = _model(937, shape=(5, 151))
    model.graph.node.append(
        helper.make_node("Dropout", ["y", "r", "t"], ["z", "mask"], seed=15)
    )
    model.graph.output.extend(
        [
            helper.make_tensor_value_info("z", TensorProto.FLOAT, [5, 151]),
            helper.make_tensor_value_info("mask", TensorProto.BOOL, [5, 151]),
        ]
    )
    data = {
        "x": np.arange(755, dtype=np.float32).reshape(5, 151),
        "r": np.array(0.65, np.float32),
        "t": np.array(True),
    }
    expected = ReferenceEvaluator(model).run(None, data)
    assert isinstance(expected, list)
    model.graph.initializer.extend(
        numpy_helper.from_array(a, name) for name, a in data.items()
    )
    prepared = prepare_model(load_model(model))
    assert [n.op_type for n in prepared.model.graph.node] == ["Dropout", "Dropout"]
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["arena_bytes"] == 624 * 4
    outputs = result.load().run({})
    for entry, reference in zip(model.graph.output, expected, strict=True):
        np.testing.assert_array_equal(outputs[entry.name], reference)


@pytest.mark.parametrize("condition", ["no_mode", "false", "zero"])
def test_known_identity_keeps_no_rng_state(tmp_path: Path, condition: str) -> None:
    model = _model(1, shape=(2, 4))
    if condition == "no_mode":
        del model.graph.node[0].input[2]
        del model.graph.input[2]
    else:
        tensor = (
            numpy_helper.from_array(np.array(False), "t")
            if condition == "false"
            else numpy_helper.from_array(np.array(0, np.float32), "r")
        )
        model.graph.initializer.append(tensor)
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["arena_bytes"] == 0
    assert "mt19937" not in result.header_path.read_text()


@pytest.mark.parametrize("seed", [-1, 2**32, 2**50])
def test_seed_must_fit_the_single_word_generator(tmp_path: Path, seed: int) -> None:
    with pytest.raises(CompileError, match="seed"):
        compile_onnx(_model(seed), tmp_path)


@pytest.mark.parametrize("invalid", ["float", "duplicate", "other"])
def test_malformed_seed_attributes_are_rejected(tmp_path: Path, invalid: str) -> None:
    model = _model(41)
    node = model.graph.node[0]
    if invalid == "float":
        node.attribute[0].CopyFrom(helper.make_attribute("seed", 3.25))
    elif invalid == "duplicate":
        node.attribute.append(helper.make_attribute("seed", 93))
    else:
        node.attribute[0].name = "random"
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_invalid_probabilities_do_not_advance_the_next_invocation(
    tmp_path: Path,
) -> None:
    model = _model(98)
    compiled = compile_onnx(model, tmp_path).load()
    x = np.ones((2, 19, 23), np.float32)
    for probability in (-1.0, 1.0, 1.25, np.nan, np.inf, -np.inf):
        with pytest.raises(HarnessError, match="status 1"):
            compiled.run(x=x, r=np.array(probability, np.float32), t=np.array(True))
    data = {"x": x, "r": np.array(0.2, np.float32), "t": np.array(True)}
    expected = ReferenceEvaluator(model).run(None, data)
    assert isinstance(expected, list)
    np.testing.assert_array_equal(compiled.run(data)["m"], expected[1])
