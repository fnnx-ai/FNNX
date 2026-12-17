from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper
from onnx.reference import ReferenceEvaluator

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError


def _model(
    op: str,
    shape: tuple[int | str, ...],
    count: int,
    output: tuple[int, ...],
    *,
    keepdims: bool = False,
) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [helper.make_node(op, ["x", "axes"], ["y"], keepdims=int(keepdims))],
            "reduce_axes",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, shape),
                helper.make_tensor_value_info("axes", TensorProto.INT64, [count]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, output)],
        ),
        opset_imports=[helper.make_opsetid("", 20)],
    )


@pytest.mark.parametrize(
    "op", ["ReduceSum", "ReduceLogSumExp", "ReduceL1", "ReduceMax"]
)
def test_one_export_handles_different_axis_sets(tmp_path: Path, op: str) -> None:
    model = _model(op, (2, 3, 2, 3), 2, (2, 3))
    compiled = compile_onnx(model, tmp_path).load()
    reference = ReferenceEvaluator(model)
    x = np.arange(36, dtype=np.float32).reshape(2, 3, 2, 3) - 16
    for axes in ([0, 1], [3, 2], [-3, -2], [1, 0]):
        feeds = {"x": x, "axes": np.array(axes, dtype=np.int64)}
        expected = reference.run(None, feeds)
        assert isinstance(expected, list)
        np.testing.assert_allclose(compiled.run(feeds)["y"], expected[0], rtol=1e-6)


def test_invalid_axes_and_shape_mismatches_return_error(tmp_path: Path) -> None:
    model = _model("ReduceMean", (2, 3, 2, 3), 2, (2, 3))
    compiled = compile_onnx(model, tmp_path).load()
    x = np.arange(36, dtype=np.float32).reshape(2, 3, 2, 3)
    # [0, 3] gives [3, 2], the right count with the wrong extents.
    for axes in (
        [0, 3],
        [0, -4],
        [4, 1],
        [-5, 0],
        [1, 3],
        [-(2**63), 2],
        [2**63 - 1, 2],
    ):
        with pytest.raises(HarnessError, match="status 1"):
            compiled.run({"x": x, "axes": np.array(axes, dtype=np.int64)})


def test_runtime_axes_keep_zero_extents_and_scalar_outputs(tmp_path: Path) -> None:
    model = _model("ReduceSum", (2, 0, 3), 1, (2, 1, 3), keepdims=True)
    compiled = compile_onnx(model, tmp_path / "empty").load()
    empty = np.zeros((2, 0, 3), dtype=np.float32)
    result = compiled.run({"x": empty, "axes": np.array([-2], dtype=np.int64)})
    np.testing.assert_array_equal(result["y"], np.zeros((2, 1, 3)))
    with pytest.raises(HarnessError, match="status 1"):
        compiled.run({"x": empty, "axes": np.array([0], dtype=np.int64)})

    scalar = _model("ReduceProd", (2, 2), 2, ())
    native = compile_onnx(scalar, tmp_path / "scalar").load()
    x = np.arange(1, 5, dtype=np.float32).reshape(2, 2)
    product = native.run({"x": x, "axes": np.array([1, 0], dtype=np.int64)})
    np.testing.assert_array_equal(product["y"], np.prod(x))


def test_runtime_axes_check_the_current_batch(tmp_path: Path) -> None:
    model = _model("ReduceMean", ("batch", 3), 1, (3,))
    compiled = compile_onnx(model, tmp_path, runtime_dims={"batch": 5}).load()
    for batch in (5, 1, 3, 2, 4):
        x = np.arange(batch * 3, dtype=np.float32).reshape(batch, 3)
        out = compiled.run({"x": x, "axes": np.array([0], dtype=np.int64)})
        np.testing.assert_array_equal(out["y"], x.mean(axis=0))
        feeds = {"x": x, "axes": np.array([-1], dtype=np.int64)}
        if batch == 3:
            np.testing.assert_array_equal(compiled.run(feeds)["y"], x.mean(axis=1))
        else:
            with pytest.raises(HarnessError, match="status 1"):
                compiled.run(feeds)


@pytest.mark.parametrize(
    ("count", "output", "keepdims"),
    [(1, (2, 1, 3), True), (2, (1, 3, 4), True), (1, (4, 2), False), (4, (), False)],
)
def test_no_axes_can_produce_the_declared_shape(
    tmp_path: Path, count: int, output: tuple[int, ...], keepdims: bool
) -> None:
    model = _model("ReduceSum", (2, 3, 4), count, output, keepdims=keepdims)
    with pytest.raises(CompileError, match="axes"):
        compile_onnx(model, tmp_path)


def test_axes_must_be_an_int64_vector(tmp_path: Path) -> None:
    model = _model("ReduceSum", (2, 3), 1, (3,))
    for elem_type, shape in ((TensorProto.INT64, [1, 1]), (TensorProto.INT32, [1])):
        axes = helper.make_tensor_value_info("axes", elem_type, shape)
        model.graph.input[1].CopyFrom(axes)
        with pytest.raises(CompileError, match="axes"):
            compile_onnx(model, tmp_path)


def test_output_shape_reaches_a_checked_reduction_through_unary_ops(
    tmp_path: Path,
) -> None:
    model = _model("ReduceSum", (2, 3, 3), 1, (2, 3))
    model.graph.node[0].output[0] = "total"
    model.graph.node.extend(
        [
            helper.make_node("Neg", ["total"], ["negative"]),
            helper.make_node("Tanh", ["negative"], ["active"]),
            helper.make_node("Cast", ["active"], ["converted"], to=TensorProto.DOUBLE),
            helper.make_node("Identity", ["converted"], ["y"]),
        ]
    )
    model.graph.output[0].type.tensor_type.elem_type = TensorProto.DOUBLE
    compiled = compile_onnx(model, tmp_path).load()
    x = np.arange(18, dtype=np.float32).reshape(2, 3, 3) / 18
    for axis in (1, -1):
        output = compiled.run({"x": x, "axes": np.array([axis], dtype=np.int64)})
        np.testing.assert_allclose(output["y"], -np.tanh(x.sum(axis=axis)), atol=1e-6)
    with pytest.raises(HarnessError, match="status 1"):
        compiled.run({"x": x, "axes": np.array([0], dtype=np.int64)})


def test_broadcast_cannot_fix_its_inputs_shape(tmp_path: Path) -> None:
    model = _model("ReduceSum", (2, 3), 1, (2, 3))
    model.graph.node[0].output[0] = "partial"
    model.graph.node.append(helper.make_node("Add", ["partial", "x"], ["y"]))
    with pytest.raises(CompileError, match="depends on input data"):
        compile_onnx(model, tmp_path)


def test_conflicting_unary_output_shapes_are_rejected(tmp_path: Path) -> None:
    model = _model("ReduceSum", (2, 3, 2), 1, (2, 3))
    model.graph.node[0].output[0] = "total"
    model.graph.node.extend(
        [
            helper.make_node("Abs", ["total"], ["y"]),
            helper.make_node("Neg", ["total"], ["z"]),
        ]
    )
    model.graph.output.append(
        helper.make_tensor_value_info("z", TensorProto.FLOAT, [3, 2])
    )
    with pytest.raises(CompileError, match="conflicting"):
        compile_onnx(model, tmp_path)
