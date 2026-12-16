from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError


def _model(
    shape: tuple[int, ...],
    axis: int,
    split_shape: tuple[int, ...] | None,
    *,
    keepdims: int = 1,
    dtype: int = TensorProto.FLOAT,
    index_type: int = TensorProto.INT64,
) -> ModelProto:
    tensor = helper.make_tensor_value_info
    inputs = [tensor("x", dtype, shape)]
    if split_shape is not None:
        inputs.append(tensor("split", index_type, split_shape))
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "SplitToSequence",
                    [x.name for x in inputs],
                    ["items"],
                    axis=axis,
                    keepdims=keepdims,
                ),
                helper.make_node("NonZero", ["x"], ["nonzero"]),
            ],
            "partition",
            inputs,
            [
                helper.make_tensor_sequence_value_info("items", dtype, None),
                tensor("nonzero", TensorProto.INT64, [len(shape), None]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 24)],
    )


@pytest.mark.parametrize("axis", [0, 1, -1])
def test_mixed_sequence_and_tensor_lengths(tmp_path: Path, axis: int) -> None:
    x = np.arange(3 * 5 * 7, dtype=np.float32).reshape(3, 5, 7)
    artifact = compile_onnx(_model(x.shape, axis, (), keepdims=0), tmp_path)
    spec = artifact.report["entrypoint"]["outputs"][0]
    assert spec["length_count"] == x.shape[axis] + 1
    assert spec["sequence_keepdims"] is True
    assert (
        f"#define {spec['macro']}_LENGTH_COUNT {x.shape[axis] + 1}"
        in artifact.header_path.read_text()
    )
    native = artifact.load()
    for width in (2, 1, 7, 2**63 - 1):
        output = native.run(x=x, split=np.array(width, dtype=np.int64))
        expected = np.split(x, list(range(width, x.shape[axis], width)), axis=axis)
        for actual, desired in zip(output["items"], expected, strict=True):
            np.testing.assert_array_equal(actual, desired)
        np.testing.assert_array_equal(output["nonzero"], np.asarray(np.nonzero(x)))
    for width in (0, -1):
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=x, split=np.array(width, dtype=np.int64))


def test_vector_lengths_are_checked_before_packing(tmp_path: Path) -> None:
    x = np.arange(2 * 7 * 3, dtype=np.float32).reshape(2, 7, 3)
    native = compile_onnx(
        _model(x.shape, -2, (3,), index_type=TensorProto.INT32), tmp_path
    ).load()
    for invalid in ([2, 3, 1], [9, 1, 2], [-1, 4, 4], [0, 2, 5], [2**31 - 1, 2, 3]):
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=x, split=np.array(invalid, dtype=np.int32))
    for widths in ([3, 2, 2], [1, 1, 5], [2, 4, 1]):
        expected = np.split(x, np.cumsum(widths)[:-1], axis=1)
        output = native.run(x=x, split=np.array(widths, dtype=np.int32))
        for actual, desired in zip(output["items"], expected, strict=True):
            np.testing.assert_array_equal(actual, desired)


@pytest.mark.parametrize("shape", [(4,), (0,), (3, 0, 2), (4, 1, 5)])
def test_removed_axis_and_empty_sequences(
    tmp_path: Path, shape: tuple[int, ...]
) -> None:
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    native = compile_onnx(_model(shape, 0, None, keepdims=0), tmp_path).load()
    items = native.run(x=x)["items"]
    for actual, desired in zip(items, x, strict=True):
        np.testing.assert_array_equal(actual, desired)


def test_constant_split_preserves_item_boundaries(tmp_path: Path) -> None:
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    model = _model(x.shape, 1, None)
    model.graph.initializer.append(numpy_helper.from_array(x, "x"))
    output = compile_onnx(model, tmp_path).load().run()
    for actual, desired in zip(output["items"], np.split(x, 4, axis=1), strict=True):
        np.testing.assert_array_equal(actual, desired)


def test_unbounded_downstream_sequence_use_is_rejected(tmp_path: Path) -> None:
    model = _model((2, 4), 0, ())
    model.graph.node.append(helper.make_node("SequenceLength", ["items"], ["count"]))
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_explicit_sequence_item_shapes_are_enforced(tmp_path: Path) -> None:
    model = _model((2, 6), 1, ())
    model.graph.output[0].CopyFrom(
        helper.make_tensor_sequence_value_info("items", TensorProto.FLOAT, [2, 2])
    )
    native = compile_onnx(model, tmp_path).load()
    x = np.arange(12, dtype=np.float32).reshape(2, 6)
    assert len(native.run(x=x, split=np.int64(2))["items"]) == 3
    with pytest.raises(HarnessError, match="status 1"):
        native.run(x=x, split=np.int64(3))
    model.graph.output[0].CopyFrom(
        helper.make_tensor_sequence_value_info("items", TensorProto.FLOAT, [2, 4])
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
