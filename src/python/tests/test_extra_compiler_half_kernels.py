import shutil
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
    inputs: dict[str, tuple[int, tuple[int, ...]]],
    outputs: dict[str, tuple[int, tuple[int, ...]]],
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
