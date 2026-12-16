from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from fnnx.extras.compilers.c.errors import CompileError

np = pytest.importorskip("numpy")
onnx = pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, ValueInfoProto, helper, numpy_helper  # noqa: E402
from onnx.reference import ReferenceEvaluator  # noqa: E402

from fnnx.extras.compilers.c import compile_onnx  # noqa: E402


def _conditional_offset(rows: int, columns: int, *, opset: int = 21) -> ModelProto:
    shape = ["rows", "columns"]
    nodes = [
        helper.make_node("Shape", ["x"], ["extent"]),
        helper.make_node("Equal", ["extent", "target"], ["matches"]),
        helper.make_node("Gather", ["matches", "zero"], ["same_rows"]),
        helper.make_node("Gather", ["matches", "one"], ["same_columns"]),
        helper.make_node("And", ["same_rows", "same_columns"], ["both"]),
        helper.make_node("Cast", ["both"], ["offset"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["x", "offset"], ["y"]),
    ]
    target = numpy_helper.from_array(np.array([rows, columns], np.int64), "target")
    graph = helper.make_graph(
        nodes,
        "conditional",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
        [
            target,
            numpy_helper.from_array(np.array(0, np.int64), "zero"),
            numpy_helper.from_array(np.array(1, np.int64), "one"),
        ],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


@pytest.mark.parametrize("opset", [21, 25, 27])
def test_interior_batch_cannot_change_a_folded_constant(
    tmp_path: Path, opset: int
) -> None:
    model = _conditional_offset(4, 2, opset=opset)
    onnx.checker.check_model(model, full_check=True)
    with pytest.raises(CompileError, match="rows=4"):
        compile_onnx(
            model, tmp_path, runtime_dims={"rows": 8}, dim_bindings={"columns": 2}
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("target", [(3, 4), (1, 3), (3, 1), (1, 1)])
def test_joint_sizes_cannot_change_a_folded_constant(
    tmp_path: Path, target: tuple[int, int]
) -> None:
    model = _conditional_offset(*target)
    model.graph.node.pop()
    model.graph.output[0].CopyFrom(
        helper.make_tensor_value_info("offset", TensorProto.FLOAT, [])
    )
    onnx.checker.check_model(model, full_check=True)
    with pytest.raises(CompileError, match=rf"rows={target[0]}, columns={target[1]}"):
        compile_onnx(model, tmp_path, runtime_dims={"rows": 6, "columns": 5})
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not shutil.which("cc"), reason="no C compiler")
def test_every_broadcast_shape_matches_onnx(tmp_path: Path) -> None:
    def tensor(name: str, dims: list[str | int]) -> ValueInfoProto:
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)

    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Add", ["x", "bias"], ["y"])],
            "broadcast",
            [tensor("x", ["rows", 3]), tensor("bias", [1, 3])],
            [tensor("y", ["rows", 3])],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )
    native = compile_onnx(model, tmp_path, runtime_dims={"rows": 9}).load()
    reference = ReferenceEvaluator(model)
    for rows in (9, 1, 8, 2, 7, 3, 6, 4, 5):
        feeds = {
            "x": np.arange(rows * 3, dtype=np.float32).reshape(rows, 3),
            "bias": np.array([[0.5, 1.0, -1.0]], np.float32),
        }
        np.testing.assert_array_equal(
            native.run(feeds)["y"], next(iter(reference.run(None, feeds)))
        )


@pytest.mark.parametrize("shift_start", [False, True])
def test_interior_slice_changes_shape_or_call_arguments(
    tmp_path: Path, shift_start: bool
) -> None:
    model = _conditional_offset(4, 2, opset=27)
    graph = model.graph
    del graph.node[-2:]
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.array([0], np.int64), "axes"),
            numpy_helper.from_array(np.array([1], np.int64), "width"),
        ]
    )
    graph.node.extend(
        [
            helper.make_node("Cast", ["both"], ["offset"], to=TensorProto.INT64),
            helper.make_node("Add", ["offset", "width"], ["end"]),
        ]
    )
    if shift_start:
        graph.node.append(helper.make_node("Unsqueeze", ["offset", "axes"], ["start"]))
    start = "start" if shift_start else "axes"
    graph.node.append(helper.make_node("Slice", ["x", start, "end"], ["y"]))
    graph.output[0].CopyFrom(
        helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 2])
    )
    onnx.checker.check_model(model, full_check=True)

    with pytest.raises(CompileError, match="rows=4"):
        compile_onnx(
            model, tmp_path, runtime_dims={"rows": 8}, dim_bindings={"columns": 2}
        )
    assert not list(tmp_path.iterdir())


def test_unrepresentable_runtime_dimension_is_rejected_before_planning(
    tmp_path: Path,
) -> None:
    with pytest.raises(CompileError, match="int32_t"):
        compile_onnx(
            _conditional_offset(4, 2),
            tmp_path,
            runtime_dims={"rows": 2**31},
            dim_bindings={"columns": 2},
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(not shutil.which("cc"), reason="no C compiler")
def test_every_matmul_combination_including_singleton_axes(tmp_path: Path) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["x", "w"], ["y"])],
            "matrix",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, ["rows", 3]),
                helper.make_tensor_value_info("w", TensorProto.FLOAT, [3, "columns"]),
            ],
            [
                helper.make_tensor_value_info(
                    "y", TensorProto.FLOAT, ["rows", "columns"]
                )
            ],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )
    native = compile_onnx(
        model, tmp_path, runtime_dims={"rows": 7, "columns": 6}
    ).load()
    reference = ReferenceEvaluator(model)
    for rows in range(1, 8):
        for columns in range(1, 7):
            feeds = {
                "x": np.arange(rows * 3, dtype=np.float32).reshape(rows, 3),
                "w": np.arange(3 * columns, dtype=np.float32).reshape(3, columns),
            }
            np.testing.assert_array_equal(
                native.run(feeds)["y"], next(iter(reference.run(None, feeds)))
            )


def test_dimension_limits_cannot_share_a_header_macro(tmp_path: Path) -> None:
    with pytest.raises(CompileError, match="same C macro"):
        compile_onnx(
            _conditional_offset(9, 2),
            tmp_path,
            runtime_dims={"rows": 4, "Rows": 8},
            dim_bindings={"columns": 2},
        )
    assert not list(tmp_path.iterdir())
