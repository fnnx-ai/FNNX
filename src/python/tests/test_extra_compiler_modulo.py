from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

import onnx

from onnx import ModelProto, TensorProto as T, helper

from fnnx.extras.compilers.c import CompileError, compile_onnx

needs_28 = pytest.mark.skipif(
    onnx.defs.onnx_opset_version() < 28, reason="ONNX opset 28 required"
)


def _model(dtype: int, version: int, mode: int | None = None) -> ModelProto:
    tensor = helper.make_tensor_value_info
    node = helper.make_node("Mod", ["x", "y"], ["result"])
    if mode is not None:
        node.attribute.append(helper.make_attribute("fmod", mode))
    graph = helper.make_graph(
        [node],
        "remainders",
        [tensor("x", dtype, [8, 1]), tensor("y", dtype, [1, 7])],
        [tensor("result", dtype, [8, 7])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", version)])


@needs_28
@pytest.mark.parametrize("dtype", [T.FLOAT16, T.BFLOAT16, T.FLOAT, T.DOUBLE])
@pytest.mark.parametrize("mode", [None, 0, 1])
def test_mod_revision_28_handles_sign_broadcast_and_infinities(
    tmp_path: Path, dtype: int, mode: int | None
) -> None:
    table = helper.tensor_dtype_to_np_dtype(dtype)
    x = np.asarray([0.0, -0.0, 7.5, -8.0, 10.0, np.inf, -np.inf, np.nan], table)[
        :, None
    ]
    y = np.asarray([2.0, -2.0, np.inf, -np.inf, 0.0, -0.0, np.nan], table)[None, :]
    compiled = compile_onnx(_model(dtype, 28, mode), tmp_path).load()
    actual = compiled.run(x=x, y=y)["result"]
    with np.errstate(invalid="ignore"):
        expected = (np.fmod if mode else np.remainder)(
            x.astype(np.float64), y.astype(np.float64)
        ).astype(table)
    np.testing.assert_array_equal(actual.astype(float), expected.astype(float))
    zeros = expected.astype(float) == 0
    np.testing.assert_array_equal(
        np.signbit(actual[zeros]), np.signbit(expected[zeros])
    )


@pytest.mark.parametrize("version", [10, 13])
def test_previous_mod_revisions_still_require_valid_mode(
    tmp_path: Path, version: int
) -> None:
    for mode in (None, 0, -1, 2):
        with pytest.raises(CompileError, match="fmod"):
            compile_onnx(_model(T.FLOAT, version, mode), tmp_path)


@pytest.mark.parametrize("dtype", [T.INT32, T.INT64])
@pytest.mark.parametrize("mode", [0, 1])
def test_integer_remainder_avoids_c_division_overflow(
    tmp_path: Path, dtype: int, mode: int
) -> None:
    typ = helper.tensor_dtype_to_np_dtype(dtype)
    x = np.array([np.iinfo(typ).min, 0, -1, 1, 7, -4, 12, 53], typ)[:, None]
    y = np.array([-1, 1, 0, 4, -4, 8, -9], typ)[None, :]
    actual = (
        compile_onnx(_model(dtype, 13, mode), tmp_path).load().run(x=x, y=y)["result"]
    )
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        expected = (np.fmod if mode else np.remainder)(x, y)
    np.testing.assert_array_equal(actual, expected)
