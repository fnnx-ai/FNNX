import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError
from fnnx.extras.compilers.c.sequence_view import (
    SequenceBuffer,
    TensorView,
    pack_sequence,
)


def _model(
    op: str,
    *,
    tensor: bool = False,
    shape: list[int | None | str] | None = None,
    result_shape: list[int | None] | None = None,
) -> ModelProto:
    dtype = TensorProto.DOUBLE
    target = TensorProto.INT64 if op == "Shape" else dtype
    array = helper.make_tensor_value_info
    sequence = helper.make_tensor_sequence_value_info
    body_inputs = [array("a", dtype, shape)]
    inputs = [sequence("first", dtype, shape)]
    if op not in ("Shape", "Identity"):
        body_inputs.append(array("b", dtype, shape))
        inputs.append((array if tensor else sequence)("second", dtype, shape))
    body = helper.make_graph(
        [helper.make_node(op, [v.name for v in body_inputs], ["out"])],
        "mapped",
        body_inputs,
        [array("out", target, result_shape)],
    )
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "SequenceMap", [v.name for v in inputs], ["result"], body=body
                )
            ],
            "iterate",
            inputs,
            [sequence("result", target, result_shape)],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


@pytest.mark.parametrize("op", ["Add", "Sub", "Mul", "Div"])
def test_mixed_rank_broadcasting_and_zero_sizes(tmp_path: Path, op: str) -> None:
    artifact = compile_onnx(_model(op), tmp_path)
    assert artifact.report["memory"]["static_bytes"] == 0
    assert artifact.report["entrypoint"]["outputs"][0]["sequence_buffer"]
    native = artifact.load()
    first = [
        np.array(2.0),
        np.arange(12.0).reshape(2, 2, 3),
        np.empty((0, 2, 3)),
        np.array([4.0]),
    ]
    second = [
        np.array(5.0),
        np.array([3.0, 2.0, 1.0]),
        np.array([2.0]),
        np.full((2, 3, 1), 2.0),
    ]
    operation = {
        "Add": np.add,
        "Sub": np.subtract,
        "Mul": np.multiply,
        "Div": np.divide,
    }[op]
    for n in (1, 0, 4, 2):
        result = native.run(first=first[:n], second=second[:n])["result"]
        for left, right, actual in zip(first[:n], second[:n], result, strict=True):
            np.testing.assert_array_equal(actual, operation(left, right))
    for other in (second[1:], [np.ones(4)] * 4):
        with pytest.raises(HarnessError, match="status 1"):
            native.run(first=first, second=other)


def test_singleton_tensor_extents_and_explicit_bindings(tmp_path: Path) -> None:
    model = _model("Add", tensor=True, shape=["M"])
    native = compile_onnx(model, tmp_path).load()
    for n in (0, 1, 7):
        x = np.arange(n, dtype=np.float64)
        output = native.run(first=[x, x], second=x)["result"]
        np.testing.assert_array_equal(output, [x + x, x + x])
    with pytest.raises(HarnessError, match="status 1"):
        native.run(first=[np.ones(2)], second=np.ones((1, 2)))
    pinned = compile_onnx(model, tmp_path / "bound", dim_bindings={"M": 3}).load()
    pinned.run(first=[np.ones(3)], second=np.ones(3))
    with pytest.raises(HarnessError, match="status 1"):
        pinned.run(first=[np.ones(2)], second=np.ones(2))


def test_shape_map_and_output_contract(tmp_path: Path) -> None:
    native = compile_onnx(_model("Shape"), tmp_path).load()
    values = [np.ones(()), np.empty((2, 0)), np.ones((2, 1, 3))]
    out = native.run(first=values)["result"]
    for result, value in zip(out, values, strict=True):
        assert result.dtype == np.int64
        np.testing.assert_array_equal(result, value.shape)
    fixed = compile_onnx(_model("Shape", result_shape=[2]), tmp_path / "fixed").load()
    fixed.run(first=[values[1]])
    with pytest.raises(HarnessError, match="status 1"):
        fixed.run(first=values)


def test_presized_map_rechecks_capacities(tmp_path: Path) -> None:
    artifact = compile_onnx(_model("Mul"), tmp_path)
    native = artifact.load()
    call = getattr(native._library, artifact.report["entrypoint"]["symbol"])
    owners: list[Any] = []
    left = pack_sequence(
        "a", [np.ones((2, 1)), np.array(2.0)], np.dtype(np.float64), owners
    )
    right = pack_sequence(
        "b", [np.ones((1, 3)), np.array(3.0)], np.dtype(np.float64), owners
    )
    out = SequenceBuffer()
    args = (
        left.ctypes.data,
        right.ctypes.data,
        ctypes.byref(out),
        native.allocate_workspace(),
    )
    assert call(*args) == 0
    assert (out.count, out.dims, out.elements) == (2, 2, 7)
    items = (TensorView * 2)()
    shape = np.zeros(2, dtype=np.int64)
    data = np.full(8, -42.0)
    out.items = ctypes.addressof(items)
    out.shapes = shape.ctypes.data
    out.data = data.ctypes.data
    out.item_capacity = 2
    out.shape_capacity = 2
    out.element_capacity = 7
    for field in ("item_capacity", "shape_capacity", "element_capacity"):
        capacity = getattr(out, field)
        setattr(out, field, capacity - 1)
        assert call(*args) == 1
        np.testing.assert_array_equal(data, np.full(8, -42.0))
        np.testing.assert_array_equal(shape, [0, 0])
        setattr(out, field, capacity)
    assert call(*args) == 0
    np.testing.assert_array_equal(data, [1, 1, 1, 1, 1, 1, 6, -42])
    np.testing.assert_array_equal(shape, [2, 3])


def test_unsupported_map_operations_do_not_get_ignored(tmp_path: Path) -> None:
    model = _model("Identity")
    model.graph.node[0].attribute[0].g.node.append(
        helper.make_node("Exp", ["a"], ["unused"])
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
