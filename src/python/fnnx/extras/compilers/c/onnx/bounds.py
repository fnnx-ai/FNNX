"""Static capacities for terminal outputs whose actual length depends on data."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass

from onnx import GraphProto, NodeProto, TensorProto, TypeProto, helper

from onnx.numpy_helper import to_array

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import element_size
from fnnx.extras.compilers.c.onnx.folding import outer_scope_names
from fnnx.extras.compilers.c.onnx.loader import normalize_domain
from fnnx.extras.compilers.c.onnx.shapes import (
    _set_tensor_type,
    static_shape,
    tensor_types,
)

Shape = tuple[int, ...]
_BOUNDED_OUTPUT_OPS = frozenset(
    {
        "NonZero",
        "Compress",
        "Unique",
        "NonMaxSuppression",
        "StringSplit",
        "StringNormalizer",
    }
)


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
    node: NodeProto, inputs: list[Shape], constants: Mapping[str, TensorProto]
) -> tuple[tuple[Shape, int | None], ...]:
    source = inputs[0]
    if node.op_type == "StringNormalizer":
        if len(source) != 1 and not (len(source) == 2 and source[0] == 1):
            raise CompileError(
                f"Node `{node.name}`: StringNormalizer requires [C] or [1, C]."
            )
        return (((*source[:-1], max(1, source[-1])), len(source) - 1),)
    if node.op_type == "StringSplit":
        count = math.prod(source)
        if not count:
            return (((*source, 0), None), (source, None))
        limit = next((a.i for a in node.attribute if a.name == "maxsplit"), None)
        if limit is None:
            return ()
        if limit < 0 or count * (limit + 1) > sys.maxsize // element_size(
            TensorProto.STRING
        ):
            raise CompileError(f"Node `{node.name}`: invalid StringSplit maxsplit.")
        return (((*source, limit + 1), len(source)), (source, None))
    if node.op_type == "NonZero":
        return (((len(source), math.prod(source)), 1),)
    if node.op_type == "Unique":
        shape, axis = selection_shape(node, source)
        vector = (shape[axis],)
        return ((shape, axis), (vector, 0), (vector, None), (vector, 0))
    if node.op_type == "Compress":
        shape, axis = selection_shape(node, source)
        if len(inputs) != 2 or len(inputs[1]) != 1:
            raise CompileError(
                f"Node `{node.name}`: Compress requires a vector condition."
            )
        width = min(shape[axis], inputs[1][0])
        return ((shape[:axis] + (width,) + shape[axis + 1 :], axis),)
    if node.op_type == "NonMaxSuppression":
        if (
            len(inputs) < 2
            or len(source) != 3
            or source[2] != 4
            or len(inputs[1]) != 3
            or inputs[1][0] != source[0]
            or inputs[1][2] != source[1]
        ):
            raise CompileError(
                f"Node `{node.name}`: NonMaxSuppression requires boxes [B,N,4] and scores [B,C,N]."
            )
        batches, classes, count = inputs[1]
        if len(node.input) < 3 or not node.input[2]:
            count = 0
        elif (limit := constants.get(node.input[2])) is not None:
            if limit.data_type != TensorProto.INT64 or math.prod(limit.dims) != 1:
                raise CompileError(
                    f"Node `{node.name}`: invalid NonMaxSuppression limit."
                )
            count = min(count, max(0, int(to_array(limit).item())))
        return (((batches * classes * count, 3), 0),)
    return ()


def _bound_loop_scans(
    graph: GraphProto,
    node: NodeProto,
    types: Mapping[str, TypeProto],
    constants: Mapping[str, TensorProto],
    terminal: set[str],
) -> dict[str, int]:
    if len(node.input) < 2:
        return {}
    count = constants.get(node.input[0])
    if count is None or count.data_type != TensorProto.INT64 or count.dims:
        return {}
    scans = node.output[len(node.input) - 2 :]
    maximum = max(0, int(to_array(count).item()))
    # A fixed sibling enforces the same iteration count for every row stream.
    fixed = next(
        (known[0] for name in scans if (known := static_shape(types.get(name)))),
        None,
    )
    capacity = maximum if fixed is None else fixed
    axes = {}
    for name in scans:
        actual = types.get(name)
        if name not in terminal or actual is None or not actual.HasField("tensor_type"):
            continue
        tensor = actual.tensor_type
        dims = tensor.shape.dim
        if not dims or dims[0].HasField("dim_value"):
            continue
        if not tensor.elem_type or any(not d.HasField("dim_value") for d in dims[1:]):
            continue
        shape = [capacity, *(d.dim_value for d in dims[1:])]
        if capacity > maximum or math.prod(shape) > sys.maxsize // element_size(
            tensor.elem_type
        ):
            raise CompileError(f"Node `{node.name}`: invalid Loop scan capacity.")
        _set_tensor_type(
            graph, name, helper.make_tensor_type_proto(tensor.elem_type, shape)
        )
        if node.input[1] and fixed is None and maximum:
            axes[name] = 0
    return axes


def bound_outputs(graph: GraphProto) -> dict[str, int]:
    """Record capacities only where no downstream operation could use them as lengths."""
    types = tensor_types(graph)
    outputs = {entry.name for entry in graph.output}
    constants = {value.name: value for value in graph.initializer}
    consumed = {
        name for node in graph.node for name in (*node.input, *outer_scope_names(node))
    }
    axes: dict[str, int] = {}
    terminal = outputs - consumed
    for node in graph.node:
        if normalize_domain(node.domain):
            continue
        if node.op_type == "Loop":
            axes.update(_bound_loop_scans(graph, node, types, constants, terminal))
            continue
        if node.op_type not in _BOUNDED_OUTPUT_OPS:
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
        capacities = _capacities(node, inputs, constants)
        if not capacities:
            continue
        if not node.output or not node.output[0] or len(node.output) > len(capacities):
            raise CompileError(f"Node `{node.name}`: invalid {node.op_type} outputs.")
        for index, name in enumerate(node.output):
            if not name:
                continue
            capacity, axis = capacities[index]
            expected = (
                types[node.input[0]].tensor_type.elem_type
                if index == 0
                and node.op_type
                in {"Compress", "Unique", "StringSplit", "StringNormalizer"}
                else TensorProto.INT64
            )
            shape, axis = _checked_shape(
                node, name, types.get(name), expected, capacity, axis
            )
            if axis is not None:
                if name not in terminal:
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


@dataclass(frozen=True)
class SequenceLayout:
    axis: int
    keepdims: bool
    width: int | None
    vector_count: int | None


def _item_width(
    declared: TypeProto | None,
    dtype: int,
    shape: Shape,
    axis: int,
    split: bool,
    keep: bool,
) -> int | None:
    if declared is None:
        return None
    item = declared.sequence_type.elem_type.tensor_type
    if item.elem_type != dtype:
        raise CompileError("SplitToSequence requires a matching tensor sequence.")
    if not item.HasField("shape"):
        return None
    expected: list[int | None] = list(shape)
    if keep:
        expected[axis] = None if split else 1
    else:
        del expected[axis]
    if len(item.shape.dim) != len(expected):
        raise CompileError("SplitToSequence has incompatible output rank.")
    width = None
    for size, dim in zip(expected, item.shape.dim, strict=True):
        if not dim.HasField("dim_value"):
            continue
        if size is None:
            width = dim.dim_value
            if width < 0 or (shape[axis] and (not width or shape[axis] % width)):
                raise CompileError("SplitToSequence has incompatible item width.")
        elif size != dim.dim_value:
            raise CompileError("SplitToSequence has incompatible output shape.")
    return width


def pack_sequences(graph: GraphProto) -> dict[str, SequenceLayout]:
    """One split copies exactly the source's elements, regardless of split widths."""
    types = tensor_types(graph)
    outputs = {entry.name for entry in graph.output}
    consumed = {
        name for node in graph.node for name in (*node.input, *outer_scope_names(node))
    }
    layouts = {}
    for node in graph.node:
        if (
            normalize_domain(node.domain)
            or node.op_type != "SplitToSequence"
            or not node.input
            or len(node.output) != 1
        ):
            continue
        name = node.output[0]
        if name not in outputs or name in consumed:
            continue
        source = types.get(node.input[0])
        shape = static_shape(source)
        if source is None or shape is None:
            continue
        dtype = source.tensor_type.elem_type
        attrs = {a.name: a.i for a in node.attribute}
        axis = attrs.get("axis", 0)
        if not -len(shape) <= axis < len(shape):
            raise CompileError("Invalid SplitToSequence axis.")
        axis %= len(shape)
        split = len(node.input) > 1 and bool(node.input[1])
        keep = split or bool(attrs.get("keepdims", 1))
        width = _item_width(types.get(name), dtype, shape, axis, split, keep)
        split_shape = static_shape(types.get(node.input[1])) if split else None
        # A vector may contain zero widths, even more entries than the input axis.
        count = split_shape[0] if split_shape and len(split_shape) == 1 else None
        layouts[name] = SequenceLayout(axis, keep, width, count)
        _set_tensor_type(graph, name, helper.make_tensor_type_proto(dtype, list(shape)))
    return layouts
