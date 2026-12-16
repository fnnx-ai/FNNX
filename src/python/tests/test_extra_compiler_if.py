from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, defs, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError


def _conditional() -> ModelProto:
    tensor = helper.make_tensor_value_info
    indices = tensor("indices", TensorProto.INT64, [2])
    x = tensor("x", TensorProto.FLOAT, [2])
    choose = tensor("choose", TensorProto.BOOL, [])
    outputs = [tensor(name, TensorProto.FLOAT, [2]) for name in ("result", "next")]
    bodies = {}
    for branch, op, other in (
        ("then_branch", "Gather", "indices"),
        ("else_branch", "Sub", "offset"),
    ):
        bodies[branch] = helper.make_graph(
            [
                helper.make_node(op, ["base", other], ["local"]),
                helper.make_node("Add", ["local", "offset"], ["increment"]),
            ],
            branch,
            [],
            [tensor(name, TensorProto.FLOAT, [2]) for name in ("local", "increment")],
        )
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Neg", ["x"], ["base"]),
                helper.make_node("If", ["choose"], ["y", "next"], **bodies),
                helper.make_node("Add", ["y", "base"], ["result"]),
            ],
            "conditional",
            [x, indices, choose],
            outputs,
            [numpy_helper.from_array(np.array([1, 2], dtype=np.float32), "offset")],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


@pytest.mark.parametrize("opset", [18, *range(20, defs.onnx_opset_version() + 1)])
def test_if_executes_only_the_selected_branch(tmp_path: Path, opset: int) -> None:
    model = _conditional()
    model.opset_import[0].version = opset
    native = compile_onnx(model, tmp_path).load()
    inputs = {
        "choose": np.array(False),
        "indices": np.array([3, -9], dtype=np.int64),
        "x": np.array([5, 6], dtype=np.float32),
    }
    result = native.run(inputs)
    np.testing.assert_array_equal(result["result"], [-11, -14])
    np.testing.assert_array_equal(result["next"], [-5, -6])
    with pytest.raises(HarnessError, match="status 1"):
        native.run({**inputs, "choose": np.array(True)})
    result = native.run(
        {**inputs, "choose": np.array(True), "indices": np.array([1, 0], np.int64)}
    )
    np.testing.assert_array_equal(result["result"], [-11, -11])
    np.testing.assert_array_equal(result["next"], [-5, -3])
    np.testing.assert_array_equal(native.run(inputs)["next"], [-5, -6])


@pytest.mark.parametrize(
    "dtype,shape", [(TensorProto.FLOAT, []), (TensorProto.BOOL, [2])]
)
def test_if_rejects_an_invalid_condition(
    tmp_path: Path, dtype: int, shape: list[int]
) -> None:
    model = _conditional()
    model.graph.input[-1].CopyFrom(
        helper.make_tensor_value_info("choose", dtype, shape)
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_if_rejects_an_unavailable_outer_capture(tmp_path: Path) -> None:
    model = _conditional()
    del model.graph.initializer[:]
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_if_rejects_mismatched_branch_results(tmp_path: Path) -> None:
    model = _conditional()
    del model.graph.node[1].attribute[0].g.output[1:]
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
