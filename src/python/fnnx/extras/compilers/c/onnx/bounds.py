"""Static capacities for terminal outputs whose actual length depends on data."""

from __future__ import annotations

import math

from onnx import GraphProto, NodeProto, TensorProto, TypeProto, helper

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.folding import outer_scope_names
from fnnx.extras.compilers.c.onnx.loader import normalize_domain
from fnnx.extras.compilers.c.onnx.shapes import (
    _set_tensor_type,
    static_shape,
    tensor_types,
)

Shape = tuple[int, ...]


def selection_shape(node: NodeProto, source: Shape) -> tuple[Shape, int]:
    axis = next((attr.i for attr in node.attribute if attr.name == "axis"), None)
    if axis is None:
        return (math.prod(source),), 0
    if not -len(source) <= axis < len(source):
        raise CompileError(
            f"Node `{node.name}`: invalid {node.op_type} axis {axis} for rank {len(source)}."
        )
    return source, axis % len(source)


def _capacities(
    node: NodeProto, inputs: list[Shape]
) -> tuple[tuple[Shape, int | None], ...]:
    source = inputs[0]
    if node.op_type == "NonZero":
        return (((len(source), math.prod(source)), 1),)
    if node.op_type == "Compress":
        shape, axis = selection_shape(node, source)
        if len(inputs) != 2 or len(inputs[1]) != 1:
            raise CompileError(
                f"Node `{node.name}`: Compress requires a vector condition."
            )
        width = min(shape[axis], inputs[1][0])
        return ((shape[:axis] + (width,) + shape[axis + 1 :], axis),)
    return ()


def bound_outputs(graph: GraphProto) -> dict[str, int]:
    """Record capacities only where no downstream operation could use them as lengths."""
    types = tensor_types(graph)
    outputs = {entry.name for entry in graph.output}
    consumed = {
        name for node in graph.node for name in (*node.input, *outer_scope_names(node))
    }
    axes: dict[str, int] = {}
    for node in graph.node:
        if normalize_domain(node.domain) or node.op_type not in {"NonZero", "Compress"}:
            continue
        inputs = [
            operand
            for name in node.input
            if name and (operand := static_shape(types.get(name))) is not None
        ]
        if (
            not node.input
            or not node.input[0]
            or not inputs
            or len(inputs) != sum(bool(name) for name in node.input)
        ):
            continue
        capacities = _capacities(node, inputs)
        if not node.output or not node.output[0] or len(node.output) > len(capacities):
            raise CompileError(f"Node `{node.name}`: invalid {node.op_type} outputs.")
        for index, name in enumerate(node.output):
            if not name:
                continue
            capacity, axis = capacities[index]
            expected = (
                types[node.input[0]].tensor_type.elem_type
                if node.op_type == "Compress"
                else TensorProto.INT64
            )
            shape, axis = _checked_shape(
                node, name, types.get(name), expected, capacity, axis
            )
            if axis is not None:
                if name not in outputs or name in consumed:
                    continue
                axes[name] = axis
            _set_tensor_type(
                graph, name, helper.make_tensor_type_proto(expected, shape)
            )
    return axes


def _checked_shape(
    node: NodeProto,
    name: str,
    actual: TypeProto | None,
    expected: int,
    capacity: Shape,
    axis: int | None,
) -> tuple[list[int], int | None]:
    if actual is not None and actual.tensor_type.elem_type not in (0, expected):
        raise CompileError(f"Node `{node.name}`: invalid output type for `{name}`.")
    shape = list(capacity)
    if actual is not None and actual.tensor_type.HasField("shape"):
        dims = actual.tensor_type.shape.dim
        if len(dims) != len(shape):
            raise CompileError(f"Node `{node.name}`: invalid output rank for `{name}`.")
        for i, dim in enumerate(dims):
            if not dim.HasField("dim_value"):
                continue
            size = dim.dim_value
            if size < 0 or size > shape[i] or (i != axis and size != shape[i]):
                raise CompileError(
                    f"Node `{node.name}`: invalid output extent for `{name}` at axis {i}."
                )
            shape[i] = size
            if axis == i:
                axis = None
    return shape, axis
