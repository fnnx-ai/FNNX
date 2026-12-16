import shutil
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, NodeProto, TensorProto as T, defs, helper

from fnnx.extras.compilers.c import CompileError, compile_onnx, harness
from fnnx.extras.compilers.c.onnx.dtypes import HALF_TYPES

pytestmark = pytest.mark.skipif(
    not any(shutil.which(name) for name in harness.COMPILER_CANDIDATES),
    reason="no system C compiler available",
)


def _model(
    node: NodeProto,
    inputs: Mapping[str, tuple[int, tuple[int, ...]]],
    outputs: Mapping[str, tuple[int, tuple[int, ...]]],
    version: int = defs.onnx_opset_version(),
) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [node],
            "half_kernels",
            [
                helper.make_tensor_value_info(name, *spec)
                for name, spec in inputs.items()
            ],
            [
                helper.make_tensor_value_info(name, *spec)
                for name, spec in outputs.items()
            ],
        ),
        opset_imports=[helper.make_opsetid("", version)],
    )


@pytest.mark.parametrize(
    "elem_type,version", [(T.FLOAT16, 11), *((t, 22) for t in sorted(HALF_TYPES))]
)
def test_grouped_convolution(elem_type: int, version: int, tmp_path: Path) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    rng = np.random.default_rng(42)
    x = rng.standard_normal((2, 4, 5, 7)).astype(dtype)
    weights = rng.standard_normal((6, 2, 2, 3)).astype(dtype)
    bias = rng.standard_normal((6,)).astype(dtype)
    model = _model(
        helper.make_node(
            "Conv",
            ["x", "weights", "bias"],
            ["y"],
            group=2,
            strides=[2, 2],
            dilations=[2, 1],
            pads=[1, 0, 1, 0],
        ),
        {
            "x": (elem_type, x.shape),
            "weights": (elem_type, weights.shape),
            "bias": (elem_type, bias.shape),
        },
        {"y": (elem_type, (2, 6, 3, 3))},
        version,
    )
    actual = (
        compile_onnx(model, tmp_path).load().run(x=x, weights=weights, bias=bias)["y"]
    )
    padded = np.pad(x.astype(np.float32), ((0, 0), (0, 0), (1, 1), (0, 0)))
    expected = np.empty(actual.shape, dtype=dtype)
    for n, c, i, j in np.ndindex(expected.shape):
        start = c // 3 * 2
        patch = padded[n, start : start + 2, i * 2 : i * 2 + 3 : 2, j * 2 : j * 2 + 3]
        expected[n, c, i, j] = np.sum(
            patch * weights[c].astype(np.float32)
        ) + np.float32(bias[c])
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("elem_type", sorted(HALF_TYPES))
def test_causal_conv_carries_history_across_short_inputs(
    elem_type: int, tmp_path: Path
) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    x = np.array([[[2], [-1]]], dtype=dtype)
    past = np.array([[[1, -2, 3], [0, -1, 2]]], dtype=dtype)
    weights = np.array([[[0.5, -1, 2, 0.25]], [[-0.25, 0.25, 1, -1]]], dtype=dtype)
    model = _model(
        helper.make_node(
            "CausalConvWithState",
            ["x", "weights", "", "past"],
            ["y", "present"],
            activation="swish",
        ),
        {
            "x": (elem_type, x.shape),
            "weights": (elem_type, weights.shape),
            "past": (elem_type, past.shape),
        },
        {"y": (elem_type, x.shape), "present": (elem_type, past.shape)},
    )
    result = compile_onnx(model, tmp_path).load().run(x=x, weights=weights, past=past)
    history = np.concatenate((past, x), axis=-1)
    dot = np.sum(
        history.astype(np.float32) * weights[:, 0].astype(np.float32),
        axis=-1,
        keepdims=True,
    )
    np.testing.assert_array_equal(result["y"], (dot / (1 + np.exp(-dot))).astype(dtype))
    np.testing.assert_array_equal(result["present"], history[:, :, 1:])


def test_conv_rejects_mixed_storage_formats(tmp_path: Path) -> None:
    model = _model(
        helper.make_node("Conv", ["x", "weights"], ["y"]),
        {"x": (T.FLOAT16, (1, 1, 3)), "weights": (T.BFLOAT16, (1, 1, 2))},
        {"y": (T.FLOAT16, (1, 1, 2))},
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize(
    "elem_type,state_type",
    [
        (T.FLOAT16, T.FLOAT),
        (T.FLOAT16, T.BFLOAT16),
        (T.BFLOAT16, T.FLOAT16),
        (T.FLOAT, T.BFLOAT16),
    ],
)
def test_linear_attention_mixed_state_and_gates(
    elem_type: int, state_type: int, tmp_path: Path
) -> None:
    from onnx.reference import ReferenceEvaluator

    inputs = {
        "query": (elem_type, (2, 5, 12)),
        "key": (elem_type, (2, 5, 6)),
        "value": (elem_type, (2, 5, 4)),
        "past": (state_type, (2, 2, 3, 2)),
        "decay": (elem_type, (2, 5, 6)),
        "beta": (elem_type, (2, 5, 1)),
    }
    model = _model(
        helper.make_node(
            "LinearAttention",
            list(inputs),
            ["y", "present"],
            q_num_heads=4,
            kv_num_heads=2,
            update_rule="gated_delta",
        ),
        inputs,
        {"y": (elem_type, (2, 5, 8)), "present": inputs["past"]},
    )
    rng = np.random.default_rng(413)
    feeds = {
        name: rng.uniform(-0.5, 0.5, size=shape).astype(
            helper.tensor_dtype_to_np_dtype(t)
        )
        for name, (t, shape) in inputs.items()
    }
    expected = ReferenceEvaluator(model).run(None, feeds)
    result = compile_onnx(model, tmp_path).load().run(feeds)
    for name, value in zip(("y", "present"), expected, strict=True):
        assert result[name].dtype == value.dtype
        np.testing.assert_allclose(
            result[name].astype(np.float32),
            value.astype(np.float32),
            rtol=1e-5,
            atol=1e-6,
        )


@pytest.mark.parametrize("elem_type", sorted(HALF_TYPES))
def test_linear_attention_keeps_sub_ulp_updates(elem_type: int, tmp_path: Path) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    inputs = {name: (elem_type, (1, 6, 1)) for name in ("q", "k", "v")}
    model = _model(
        helper.make_node(
            "LinearAttention",
            list(inputs),
            ["y", "present"],
            q_num_heads=1,
            kv_num_heads=1,
            update_rule="linear",
        ),
        inputs,
        {"y": inputs["q"], "present": (elem_type, (1, 1, 1, 1))},
    )
    delta = 2.0 ** (-12 if elem_type == T.FLOAT16 else -9)
    q = np.ones((1, 6, 1), dtype=dtype)
    v = np.full_like(q, delta)
    v[:, 0] = 1
    result = compile_onnx(model, tmp_path).load().run(q=q, k=q, v=v)
    expected = np.cumsum(v.astype(np.float32), axis=1).astype(dtype)
    np.testing.assert_array_equal(result["y"], expected)
    np.testing.assert_array_equal(result["present"], expected[:, -1:, :, None])


def test_linear_attention_rejects_mixed_gate_storage(tmp_path: Path) -> None:
    inputs = {name: (T.FLOAT16, (1, 3, 1)) for name in ("q", "k", "v")}
    inputs["gate"] = (T.BFLOAT16, (1, 3, 1))
    model = _model(
        helper.make_node(
            "LinearAttention",
            ["q", "k", "v", "", "gate"],
            ["y", "present"],
            q_num_heads=1,
            kv_num_heads=1,
            update_rule="gated",
        ),
        inputs,
        {"y": inputs["q"], "present": (T.FLOAT16, (1, 1, 1, 1))},
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("elem_type", sorted(HALF_TYPES))
@pytest.mark.parametrize("mode", [0, 2, 3])
def test_attention_with_mask_and_past(
    elem_type: int, mode: int, tmp_path: Path
) -> None:
    from onnx.reference import ReferenceEvaluator

    inputs = {
        "q": (elem_type, (2, 4, 3, 5)),
        "k": (elem_type, (2, 2, 3, 5)),
        "v": (elem_type, (2, 2, 3, 4)),
        "mask": (T.BOOL if mode == 3 else elem_type, (3, 5)),
        "past_k": (elem_type, (2, 2, 2, 5)),
        "past_v": (elem_type, (2, 2, 2, 4)),
    }
    outputs = {
        "y": (elem_type, (2, 4, 3, 4)),
        "present_k": (elem_type, (2, 2, 5, 5)),
        "present_v": (elem_type, (2, 2, 5, 4)),
        "qk": (elem_type, (2, 4, 3, 5)),
    }
    model = _model(
        helper.make_node(
            "Attention",
            list(inputs),
            list(outputs),
            qk_matmul_output_mode=mode,
            softcap=2.0,
            softmax_precision=T.FLOAT,
        ),
        inputs,
        outputs,
    )
    rng = np.random.default_rng(312)
    feeds = {
        name: rng.uniform(-1, 1, size=shape).astype(helper.tensor_dtype_to_np_dtype(t))
        for name, (t, shape) in inputs.items()
    }
    feeds["mask"][:, 1] = False if mode == 3 else -np.inf
    expected = ReferenceEvaluator(model).run(None, feeds)
    result = compile_onnx(model, tmp_path).load().run(feeds)
    for name, value in zip(outputs, expected, strict=True):
        np.testing.assert_array_equal(result[name], value)


def test_attention_rejects_mixed_mask_format(tmp_path: Path) -> None:
    inputs = {name: (T.FLOAT16, (1, 1, 3, 2)) for name in ("q", "k", "v")}
    model = _model(
        helper.make_node("Attention", [*inputs, "mask"], ["y"]),
        {**inputs, "mask": (T.BFLOAT16, (3, 3))},
        {"y": inputs["q"]},
    )
    with pytest.raises(CompileError, match="attn_mask"):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("elem_type", sorted(HALF_TYPES))
@pytest.mark.parametrize("vector", [False, True])
def test_matmul_broadcast_half_dot_products(
    elem_type: int, vector: bool, tmp_path: Path
) -> None:
    rng = np.random.default_rng(128)
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    left = rng.standard_normal((7,) if vector else (2, 1, 3, 7)).astype(dtype)
    right = rng.standard_normal((4, 7, 5)).astype(dtype)
    expected = left.astype(np.float32) @ right.astype(np.float32)
    model = _model(
        helper.make_node("MatMul", ["left", "right"], ["y"]),
        {"left": (elem_type, left.shape), "right": (elem_type, right.shape)},
        {"y": (elem_type, expected.shape)},
    )
    actual = compile_onnx(model, tmp_path).load().run(left=left, right=right)["y"]
    np.testing.assert_array_equal(actual, expected.astype(dtype))


@pytest.mark.parametrize(
    "elem_type,version", [(T.FLOAT16, 11), *((t, 13) for t in sorted(HALF_TYPES))]
)
def test_softmax_nonfinal_axis_with_extremes(
    elem_type: int, version: int, tmp_path: Path
) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    x = np.array(
        [
            [[5, 32], [50, 32], [np.nan, 31]],
            [[10000, -10], [10000, -11], [-np.inf, -11]],
        ],
        dtype=dtype,
    )
    model = _model(
        helper.make_node("Softmax", ["x"], ["y"], axis=1),
        {"x": (elem_type, x.shape)},
        {"y": (elem_type, x.shape)},
        version,
    )
    full = x.astype(np.float32)
    axes = (1, 2) if version < 13 else (1,)
    weights = np.exp(full - np.max(full, axis=axes, keepdims=True))
    expected = weights / np.sum(weights, axis=axes, keepdims=True)
    actual = compile_onnx(model, tmp_path).load().run(x=x)["y"]
    np.testing.assert_array_equal(
        actual.astype(np.float32), expected.astype(dtype).astype(np.float32)
    )


def test_matmul_rejects_mixed_half_formats(tmp_path: Path) -> None:
    model = _model(
        helper.make_node("MatMul", ["left", "right"], ["y"]),
        {"left": (T.FLOAT16, (2, 3)), "right": (T.BFLOAT16, (3, 1))},
        {"y": (T.FLOAT16, (2, 1))},
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("elem_type", sorted(HALF_TYPES))
@pytest.mark.parametrize("op", ["ReduceMax", "ReduceMin"])
@pytest.mark.parametrize("runtime", [False, True])
def test_half_extrema(elem_type: int, op: str, runtime: bool, tmp_path: Path) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    x = np.array(
        [[-1.25, -np.inf, -7], [np.inf, 2, 0], [1, np.nan, -1], [np.nan, 3, 5]],
        dtype=dtype,
    )
    inputs = {"x": (elem_type, x.shape)}
    if runtime:
        inputs["axes"] = (T.INT64, (1,))
    model = _model(
        helper.make_node(op, list(inputs), ["y"], axes=[1], keepdims=0)
        if not runtime
        else helper.make_node(op, list(inputs), ["y"], keepdims=0),
        inputs,
        {"y": (elem_type, (len(x),))},
        20 if runtime else 13,
    )
    run = compile_onnx(model, tmp_path).load().run
    actual = (
        run(x=x, axes=np.array([-1], dtype=np.int64))["y"] if runtime else run(x=x)["y"]
    )
    reduce = np.max if op == "ReduceMax" else np.min
    assert actual.dtype == dtype
    np.testing.assert_array_equal(
        actual.astype(np.float32), reduce(x.astype(np.float32), axis=1)
    )


@pytest.mark.parametrize("elem_type", sorted(HALF_TYPES))
@pytest.mark.parametrize("op", ["ReduceMax", "ReduceMin"])
def test_empty_half_extrema(elem_type: int, op: str, tmp_path: Path) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    model = _model(
        helper.make_node(op, ["x"], ["y"], axes=[0]),
        {"x": (elem_type, (0, 3))},
        {"y": (elem_type, (1, 3))},
        13,
    )
    actual = (
        compile_onnx(model, tmp_path).load().run(x=np.empty((0, 3), dtype=dtype))["y"]
    )
    np.testing.assert_array_equal(
        actual, np.full((1, 3), -np.inf if op == "ReduceMax" else np.inf, dtype=dtype)
    )


@pytest.mark.parametrize("elem_type", sorted(HALF_TYPES))
@pytest.mark.parametrize("mode", ["constant", "edge"])
def test_half_pad_retains_bits(elem_type: int, mode: str, tmp_path: Path) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    x = np.array([4.5, -0.0, np.nan, 2.5], dtype=dtype)
    fill = np.array(-np.inf, dtype=dtype)
    model = _model(
        helper.make_node("Pad", ["x", "pads", "fill"], ["y"], mode=mode),
        {"x": (elem_type, (4,)), "pads": (T.INT64, (2,)), "fill": (elem_type, ())},
        {"y": (elem_type, (5,))},
        13,
    )
    actual = (
        compile_onnx(model, tmp_path)
        .load()
        .run(x=x, pads=np.array([-1, 2], dtype=np.int64), fill=fill)["y"]
    )
    expected = np.concatenate(
        (x[1:], np.repeat(fill if mode == "constant" else x[-1], 2))
    )
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))


def test_legacy_float16_pad_attribute(tmp_path: Path) -> None:
    model = _model(
        helper.make_node("Pad", ["x"], ["y"], pads=[2, 0], value=-1.375),
        {"x": (T.FLOAT16, (1,))},
        {"y": (T.FLOAT16, (3,))},
        2,
    )
    actual = (
        compile_onnx(model, tmp_path).load().run(x=np.array([1], dtype=np.float16))["y"]
    )
    np.testing.assert_array_equal(actual, [-1.375, -1.375, 1])


@pytest.mark.parametrize("op", ["Pad", "ReduceMax", "ReduceMin"])
def test_old_opsets_disallow_bfloat16(op: str, tmp_path: Path) -> None:
    model = _model(
        helper.make_node(op, ["x", "pads"], ["y"])
        if op == "Pad"
        else helper.make_node(op, ["x"], ["y"]),
        {"x": (T.BFLOAT16, (1,)), "pads": (T.INT64, (2,))}
        if op == "Pad"
        else {"x": (T.BFLOAT16, (1,))},
        {"y": (T.BFLOAT16, (1,))},
        11,
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("opset,axis", [(11, 2), (13, 1), (13, -1)])
def test_fp16_softmax_rounds_each_stage(tmp_path: Path, opset: int, axis: int) -> None:
    x = np.random.default_rng(4137).normal(size=(2, 5, 7)).astype(np.float16)
    model = _model(
        helper.make_node("Softmax", ["x"], ["y"], axis=axis),
        {"x": (T.FLOAT16, x.shape)},
        {"y": (T.FLOAT16, x.shape)},
        opset,
    )
    shifted = x - x.max(axis=axis, keepdims=True)
    weights = np.exp(shifted)
    # Accumulate in float for every row, including noncontiguous axes.
    total = weights.sum(axis=axis, keepdims=True, dtype=np.float32).astype(np.float16)
    expected = weights / total
    actual = compile_onnx(model, tmp_path).load().run(x=x)["y"]
    np.testing.assert_array_equal(actual, expected)


def test_fp16_softmax_large_denominator_remains_finite(tmp_path: Path) -> None:
    x = np.zeros(65536, dtype=np.float16)
    model = _model(
        helper.make_node("Softmax", ["x"], ["y"]),
        {"x": (T.FLOAT16, x.shape)},
        {"y": (T.FLOAT16, x.shape)},
        13,
    )
    actual = compile_onnx(model, tmp_path).load().run(x=x)["y"]
    np.testing.assert_array_equal(actual, np.full_like(x, 1 / x.size))
