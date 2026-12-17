from __future__ import annotations

from pathlib import Path

import pytest

from fnnx.extras.compilers.c.errors import CompileError, HarnessError

pytest.importorskip("onnx")
np = pytest.importorskip("numpy")

from fnnx.extras.compilers.c import compile_onnx  # noqa: E402
from fnnx.extras.compilers.c.onnx.sequences import lower_sequences  # noqa: E402
from onnx import ModelProto, TensorProto, helper, numpy_helper  # noqa: E402

_tensor = helper.make_tensor_value_info


@pytest.mark.parametrize("opset", [11, 13, 21])
def test_internal_edits_share_items_and_preserve_order(
    tmp_path: Path, opset: int
) -> None:
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "SequenceEmpty", [], ["empty"], dtype=TensorProto.INT64
                ),
                helper.make_node("SequenceInsert", ["empty", "x"], ["first"]),
                helper.make_node("SequenceInsert", ["first", "y"], ["both"]),
                helper.make_node("SequenceInsert", ["both", "z", "last"], ["longer"]),
                helper.make_node("SequenceErase", ["longer", "zero"], ["suffix"]),
                helper.make_node("SequenceAt", ["both", "zero"], ["head"]),
                helper.make_node("SequenceAt", ["suffix", "last"], ["tail"]),
                helper.make_node("SequenceLength", ["longer"], ["count"]),
                helper.make_node(
                    "ConcatFromSequence", ["longer"], ["stacked"], axis=-1, new_axis=1
                ),
                helper.make_node("ConcatFromSequence", ["suffix"], ["joined"], axis=0),
            ],
            "sequence",
            [_tensor(name, TensorProto.INT64, [2, 3]) for name in ("x", "y", "z")],
            [
                helper.make_empty_tensor_value_info(name)
                for name in ("head", "tail", "count", "stacked", "joined")
            ],
            initializer=[
                helper.make_tensor("zero", TensorProto.INT32, [], [0]),
                helper.make_tensor("last", TensorProto.INT64, [], [-1]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", opset)],
    )
    compiled = compile_onnx(model, tmp_path).load()
    x, y, z = np.arange(18, dtype=np.int64).reshape(3, 2, 3)
    result = compiled.run(x=x, y=y, z=z)
    np.testing.assert_array_equal(result["head"], x)
    np.testing.assert_array_equal(result["tail"], y)
    np.testing.assert_array_equal(result["count"], 3)
    np.testing.assert_array_equal(result["stacked"], np.stack([x, z, y], axis=-1))
    np.testing.assert_array_equal(result["joined"], np.concatenate([z, y], axis=0))


@pytest.mark.parametrize(
    ("split", "expected"),
    [
        (None, 10),
        (4, slice(8, 11)),
        ([3, 2, 6], slice(5, 11)),
        ([11, 0], slice(11, 11)),
    ],
)
def test_static_partition_materializes_only_selected_piece(
    tmp_path: Path, split: int | list[int] | None, expected: int | slice
) -> None:
    constants = [helper.make_tensor("pos", TensorProto.INT64, [], [-1])]
    operands = ["x"]
    if split is not None:
        constants.append(
            numpy_helper.from_array(np.asarray(split, dtype=np.int64), "split")
        )
        operands.append("split")
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "SplitToSequence", operands, ["parts"], axis=-2, keepdims=0
                ),
                helper.make_node("SequenceAt", ["parts", "pos"], ["y"]),
            ],
            "part",
            [_tensor("x", TensorProto.DOUBLE, [2, 11, 3])],
            [helper.make_empty_tensor_value_info("y")],
            initializer=constants,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )
    compiled = compile_onnx(model, tmp_path).load()
    x = np.arange(66, dtype=np.float64).reshape(2, 11, 3)
    np.testing.assert_array_equal(compiled.run(x=x)["y"], x[:, expected, :])


def _length(count: int, dtype: int) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "SplitToSequence", ["part", "remaining"], ["parts"], axis=-1
                ),
                helper.make_node("SequenceLength", ["parts"], ["y"]),
            ],
            "length",
            [
                _tensor("part", TensorProto.FLOAT, [2, "n"]),
                _tensor("remaining", dtype, [count]),
            ],
            [_tensor("y", TensorProto.INT64, [])],
        ),
        opset_imports=[helper.make_opsetid("", 12)],
    )


@pytest.mark.parametrize("dtype", [TensorProto.INT32, TensorProto.INT64])
@pytest.mark.parametrize(
    ("width", "lengths"),
    [(0, []), (0, [0, 0]), (1, [1]), (7, [0, 5, 2]), (11, [4, 3, 2, 2])],
)
def test_length_of_runtime_vector_partition(
    tmp_path: Path, width: int, lengths: list[int], dtype: int
) -> None:
    model = _length(len(lengths), dtype)
    compiled = compile_onnx(model, tmp_path, dim_bindings={"n": width}).load()
    x = np.zeros((2, width), dtype=np.float32)
    parts = np.array(lengths, dtype=helper.tensor_dtype_to_np_dtype(dtype))
    assert compiled.run(part=x, remaining=parts)["y"].item() == len(parts)
    if lengths:
        for invalid in (-1, width + 1, np.iinfo(parts.dtype).max):
            parts[-1] = invalid
            with pytest.raises(HarnessError, match="status 1"):
                compiled.run(part=x, remaining=parts)


def test_runtime_split_total_scales_with_input_width(tmp_path: Path) -> None:
    compiled = compile_onnx(
        _length(3, TensorProto.INT64), tmp_path, runtime_dims={"n": 9}
    ).load()
    for width in range(1, 10):
        x = np.zeros((2, width), dtype=np.float32)
        parts = np.array([0, width - 1, 1], dtype=np.int64)
        assert compiled.run(part=x, remaining=parts)["y"].item() == 3
        with pytest.raises(HarnessError, match="status 1"):
            compiled.run(part=x, remaining=parts + 1)


def test_internal_sequence_index_validation(tmp_path: Path) -> None:
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("SequenceConstruct", ["x", "x"], ["both"]),
                helper.make_node("SequenceAt", ["both", "pos"], ["y"]),
            ],
            "index",
            [_tensor("x", TensorProto.FLOAT, [2])],
            [_tensor("y", TensorProto.FLOAT, [2])],
            initializer=[helper.make_tensor("pos", TensorProto.INT64, [], [-3])],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )
    with pytest.raises(CompileError, match="outside sequence"):
        compile_onnx(model, tmp_path)


def test_exposed_or_captured_sequence_not_rewritten() -> None:
    model = _length(3, TensorProto.INT64)
    model.graph.output.append(helper.make_empty_tensor_value_info("parts"))
    original = model.SerializeToString()
    assert not lower_sequences(model.graph, {"": 12}, {})
    assert model.SerializeToString() == original
    del model.graph.output[-1]
    branch = helper.make_graph(
        [helper.make_node("SequenceLength", ["parts"], ["n"])],
        "branch",
        [],
        [_tensor("n", TensorProto.INT64, [])],
    )
    model.graph.node.append(
        helper.make_node("If", ["flag"], ["z"], then_branch=branch, else_branch=branch)
    )
    original = model.SerializeToString()
    assert not lower_sequences(model.graph, {"": 12}, {})
    assert model.SerializeToString() == original
