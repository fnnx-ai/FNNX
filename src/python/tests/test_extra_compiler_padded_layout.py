from __future__ import annotations

from pathlib import Path

import pytest

from fnnx.extras.compilers.c.errors import CompileError, HarnessError

pytest.importorskip("onnx")
np = pytest.importorskip("numpy")

from fnnx.extras.compilers.c import compile_onnx  # noqa: E402
from onnx import ModelProto, TensorProto, helper  # noqa: E402
from onnx.reference import ReferenceEvaluator  # noqa: E402


def _padded_view(length: int) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Max", ["end", "minimum"], ["total"]),
                helper.make_node("Sub", ["total", "width"], ["right"]),
                helper.make_node("Concat", ["zero", "right"], ["pads"], axis=0),
                helper.make_node("Pad", ["x", "pads", "", "axis"], ["padded"]),
                helper.make_node("Shape", ["padded"], ["extents"]),
                helper.make_node("Slice", ["padded", "zero", "end", "axis"], ["y"]),
            ],
            "view",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 7]),
                helper.make_tensor_value_info("end", TensorProto.INT64, [1]),
            ],
            [
                helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, length]),
                helper.make_tensor_value_info("extents", TensorProto.INT64, [2]),
            ],
            initializer=[
                helper.make_tensor(name, TensorProto.INT64, [1], [value])
                for name, value in (
                    ("minimum", 9),
                    ("width", 7),
                    ("zero", 0),
                    ("axis", -1),
                )
            ],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )


@pytest.mark.parametrize("length", [0, 1, 4, 9, 13])
def test_pad_extent_inferred_without_specializing_slice_end(
    tmp_path: Path, length: int
) -> None:
    model = _padded_view(length)
    reference = ReferenceEvaluator(model)
    compiled = compile_onnx(model, tmp_path).load()
    x = np.arange(14, dtype=np.float32).reshape(2, 7)
    for end in (-10, -9, -8, -5, 0, 1, 4, 9, 13, 30):
        feeds = {"x": x, "end": np.array([end], dtype=np.int64)}
        expected = reference.run(None, feeds)
        assert isinstance(expected, list)
        if expected[0].shape[1] != length:
            with pytest.raises(HarnessError, match="status 1"):
                compiled.run(feeds)
            continue
        actual = compiled.run(feeds)
        np.testing.assert_array_equal(actual["y"], expected[0])
        np.testing.assert_array_equal(actual["extents"], expected[1])


def test_padding_and_slicing_with_different_offsets(tmp_path: Path) -> None:
    model = _padded_view(8)
    graph = model.graph
    graph.initializer.append(helper.make_tensor("third", TensorProto.INT64, [1], [3]))
    graph.node.insert(2, helper.make_node("Div", ["right", "third"], ["left"]))
    graph.node.insert(3, helper.make_node("Sub", ["right", "left"], ["remainder"]))
    graph.node[4].input[:] = ["remainder", "left"]
    graph.node.insert(7, helper.make_node("Gather", ["extents", "axis"], ["actual"]))
    graph.node.insert(8, helper.make_node("Sub", ["actual", "end"], ["unused"]))
    graph.node.insert(9, helper.make_node("Div", ["unused", "third"], ["start"]))
    graph.node.insert(10, helper.make_node("Add", ["end", "start"], ["stop"]))
    graph.node[-1].input[:] = ["padded", "start", "stop", "axis"]
    compiled = compile_onnx(model, tmp_path).load()
    x = np.arange(14, dtype=np.float32).reshape(2, 7)
    actual = compiled.run(x=x, end=np.array([8], dtype=np.int64))
    np.testing.assert_array_equal(actual["y"], np.pad(x, ((0, 0), (2, 0)))[:, :8])


@pytest.mark.parametrize("operand", ["start", "end", "step"])
def test_unproven_padded_extent_still_rejected(tmp_path: Path, operand: str) -> None:
    model = _padded_view(4)
    node = model.graph.node[-1]
    if operand == "start":
        node.input[1] = "width"
    elif operand == "end":
        node.input[2] = "minimum"
    else:
        node.input.append("width")
    with pytest.raises(CompileError, match="Pad"):
        compile_onnx(model, tmp_path)


def test_inconsistent_pad_constraints_rejected(tmp_path: Path) -> None:
    model = _padded_view(4)
    model.graph.node.append(
        helper.make_node("Slice", ["padded", "zero", "end", "axis"], ["other"])
    )
    model.graph.output.append(
        helper.make_tensor_value_info("other", TensorProto.FLOAT, [2, 13])
    )
    with pytest.raises(CompileError, match="Conflicting padded extents"):
        compile_onnx(model, tmp_path)


def test_unknown_batch_of_unsliced_axes(tmp_path: Path) -> None:
    model = _padded_view(5)
    del model.graph.output[1]
    del model.graph.node[4]
    for tensor in (model.graph.input[0], model.graph.output[0]):
        tensor.type.tensor_type.shape.dim[0].dim_param = "batch"
    compiled = compile_onnx(model, tmp_path, runtime_dims={"batch": 6}).load()
    for batch in (1, 2, 6):
        x = np.arange(batch * 7, dtype=np.float32).reshape(batch, 7)
        actual = compiled.run(x=x, end=np.array([5], dtype=np.int64))
        np.testing.assert_array_equal(actual["y"], x[:, :5])


def test_constant_total_padding_has_fixed_shape(tmp_path: Path) -> None:
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Sub", ["extra", "left"], ["right"]),
                helper.make_node("Concat", ["left", "right"], ["pads"], axis=0),
                helper.make_node("Pad", ["x", "pads"], ["y"]),
            ],
            "slide",
            [
                helper.make_tensor_value_info("x", TensorProto.INT32, [6]),
                helper.make_tensor_value_info("left", TensorProto.INT64, [1]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.INT32, [None])],
            initializer=[helper.make_tensor("extra", TensorProto.INT64, [1], [4])],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )
    artifact = compile_onnx(model, tmp_path)
    assert artifact.report["entrypoint"]["outputs"][0]["shape"] == [10]
    compiled = artifact.load()
    x = np.arange(6, dtype=np.int32)
    for left in range(5):
        actual = compiled.run(x=x, left=np.array([left], dtype=np.int64))
        np.testing.assert_array_equal(actual["y"], np.pad(x, (left, 4 - left)))
