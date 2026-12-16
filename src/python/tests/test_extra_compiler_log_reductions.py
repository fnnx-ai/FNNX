from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto as T, defs, helper

from fnnx.extras.compilers.c import CompileError, HarnessError, compile_onnx

needs_28 = pytest.mark.skipif(
    defs.onnx_opset_version() < 28, reason="ONNX opset 28 required"
)


def _model(op: str, version: int, dtype: int) -> ModelProto:
    tensor = helper.make_tensor_value_info
    graph = helper.make_graph(
        [helper.make_node(op, ["x", "axes"], ["result"], keepdims=0)],
        "log_reduce",
        [tensor("x", dtype, [3, 3]), tensor("axes", T.INT64, [1])],
        [tensor("result", dtype, [3])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", version)])


@needs_28
@pytest.mark.parametrize("op", ["ReduceLogSum", "ReduceLogSumExp"])
@pytest.mark.parametrize("dtype", [T.FLOAT, T.DOUBLE])
def test_log_reductions_validate_runtime_axes_and_types(
    tmp_path: Path, op: str, dtype: int
) -> None:
    x = np.arange(1, 10, dtype=helper.tensor_dtype_to_np_dtype(dtype)).reshape(3, 3)
    compiled = compile_onnx(_model(op, 28, dtype), tmp_path).load()
    for axis in (0, -1):
        actual = compiled.run(x=x, axes=np.array([axis], np.int64))["result"]
        data = np.exp(x) if op == "ReduceLogSumExp" else x
        np.testing.assert_allclose(actual, np.log(data.sum(axis=axis)), rtol=1e-6)
    with pytest.raises(HarnessError, match="status 1"):
        compiled.run(x=x, axes=np.array([2], np.int64))
    with pytest.raises(CompileError):
        compile_onnx(_model(op, 28, T.INT32), tmp_path / "int")


@pytest.mark.parametrize("dtype", [T.FLOAT, T.DOUBLE])
def test_log_sum_exp_infinite_limits(tmp_path: Path, dtype: int) -> None:
    compiled = compile_onnx(_model("ReduceLogSumExp", 18, dtype), tmp_path).load()
    x = np.array(
        [[-np.inf] * 3, [1.0, np.inf, -3.0], [np.nan, 2.0, np.inf]],
        dtype=helper.tensor_dtype_to_np_dtype(dtype),
    )
    actual = compiled.run(x=x, axes=np.array([1], np.int64))["result"]
    np.testing.assert_array_equal(actual, [-np.inf, np.inf, np.nan])
