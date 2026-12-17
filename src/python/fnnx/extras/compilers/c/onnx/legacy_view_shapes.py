"""Shape inference for the earliest attribute and single-axis ONNX views."""

from __future__ import annotations

import math
from collections.abc import Mapping

from onnx import ModelProto, NodeProto, TensorProto, TypeProto
from onnx.numpy_helper import to_array

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.loader import normalize_domain
from fnnx.extras.compilers.c.onnx.shapes import (
    _attribute,
    _resolve_alias,
    static_shape,
    tensor_types,
)

_Shape = tuple[int, ...]
# Later revisions are inferred by ONNX.
_LAST_OPSET = {"Reshape": 4, "Concat": 3, "Split": 1, "Tile": 5, "Slice": 9}


def _reshape(node: NodeProto, source: _Shape) -> _Shape:
    attr = _attribute(node, "shape")
    if attr is None:
        raise CompileError("Reshape-1 requires a shape attribute.")
    dims = list(attr.ints)
    for i, size in enumerate(dims):
        if size < -1 or (size == 0 and i >= len(source)):
            raise CompileError(f"Invalid Reshape-1 dimension {size} at axis {i}.")
        if size == 0:
            dims[i] = source[i]
    count = math.prod(source)
    if -1 in dims:
        i = dims.index(-1)
        dims[i] = 1
        known = math.prod(dims)
        if -1 in dims or not known or count % known:
            raise CompileError("Cannot infer a unique Reshape-1 dimension.")
        dims[i] = count // known
    if math.prod(dims) != count:
        raise CompileError("Reshape-1 must preserve the number of elements.")
    return tuple(dims)


def _axis(value: int, rank: int) -> int:
    if not -rank <= value < rank:
        raise CompileError(f"Axis {value} is out of range for a rank-{rank} tensor.")
    return value % rank


def _integers(value: TensorProto, count: int) -> tuple[int, ...]:
    # Split-1 and Tile-1 declare even their integer-valued controls as floating tensors.
    values = to_array(value).reshape(-1)
    if values.size != count or any(not float(x).is_integer() for x in values):
        raise CompileError(f"Expected {count} integer value(s) in `{value.name}`.")
    return tuple(int(x) for x in values)


def tile_repeats(
    node: NodeProto, rank: int, constants: Mapping[str, TensorProto]
) -> _Shape | None:
    if len(node.input) != 3:
        raise CompileError("Tile-1 requires data, count and axis.")
    tiles, axis = (constants.get(name) for name in node.input[1:])
    if tiles is None or axis is None:
        return None
    (count,) = _integers(tiles, 1)
    (index,) = _integers(axis, 1)
    if not 0 <= count < 2**63:
        raise CompileError("Tile-1 requires a nonnegative repeat count.")
    repeats = [1] * rank
    repeats[_axis(index, rank)] = count
    return tuple(repeats)


def _split(
    node: NodeProto, width: int, constants: Mapping[str, TensorProto]
) -> _Shape | None:
    count = len(node.output)
    attr = _attribute(node, "split")
    if len(node.input) > 1 and node.input[1]:
        if attr is not None:
            raise CompileError("Split-1 received two specifications of its lengths.")
        operand = constants.get(node.input[1])
        if operand is None:
            return None
        if tuple(operand.dims) != (count,):
            raise CompileError("Split-1 expects a vector of lengths.")
        lengths = _integers(operand, count)
    elif attr is not None:
        lengths = tuple(attr.ints)
    else:
        lengths = (width // count,) * count
    if len(lengths) != count or min(lengths) < 0 or sum(lengths) != width:
        raise CompileError(f"Split-1 lengths must partition axis of size {width}.")
    return lengths


def _slice(node: NodeProto, source: _Shape) -> _Shape:
    starts, ends, axes = (_attribute(node, name) for name in ("starts", "ends", "axes"))
    if starts is None or ends is None:
        raise CompileError("Slice-1 requires starts and ends.")
    indices = range(len(starts.ints)) if axes is None else axes.ints
    if not len(indices) == len(starts.ints) == len(ends.ints):
        raise CompileError("Slice-1 requires one start and end per axis.")
    shape = list(source)
    for axis, start, end in zip(indices, starts.ints, ends.ints, strict=True):
        index = _axis(axis, len(source))
        first, stop, _ = slice(start, end).indices(source[index])
        shape[index] = max(0, stop - first)
    return tuple(shape)


def _layouts(
    node: NodeProto,
    source: _Shape,
    types: Mapping[str, TypeProto],
    constants: Mapping[str, TensorProto],
) -> tuple[_Shape, ...]:
    if node.op_type == "Slice":
        return (_slice(node, source),)
    if node.op_type == "Reshape":
        return (_reshape(node, source),)
    if node.op_type == "Tile":
        repeats = tile_repeats(node, len(source), constants)
        if repeats is None:
            return ()
        return (tuple(n * r for n, r in zip(source, repeats, strict=True)),)

    attr = _attribute(node, "axis")
    default = 1 if node.op_type == "Concat" else 0
    axis = _axis(attr.i if attr is not None else default, len(source))
    if node.op_type == "Concat":
        total = 0
        for name in node.input:
            shape = static_shape(types.get(name))
            if shape is None:
                return ()
            if len(shape) != len(source):
                raise CompileError("Concat-1 requires equal input ranks.")
            total += shape[axis]
        widths: _Shape = (total,)
    else:
        widths = _split(node, source[axis], constants) or ()
    return tuple(source[:axis] + (size,) + source[axis + 1 :] for size in widths)


def infer_legacy_view_shapes(model: ModelProto) -> bool:
    opset = next(
        (o.version for o in model.opset_import if not normalize_domain(o.domain)), 0
    )
    graph = model.graph
    types = tensor_types(graph)
    constants = {t.name: t for t in graph.initializer}
    changed = False
    for node in graph.node:
        if (
            not 0 < opset <= _LAST_OPSET.get(node.op_type, 0)
            or normalize_domain(node.domain)
            or not node.input
            or not node.output
        ):
            continue
        source = types.get(node.input[0])
        shape = static_shape(source)
        if source is None or shape is None:
            continue
        outputs = _layouts(node, shape, types, constants)
        if not outputs:
            continue
        if len(outputs) != len(node.output):
            raise CompileError(f"Unexpected number of {node.op_type} outputs.")
        for name, dims in zip(node.output, outputs, strict=True):
            if any(d >= 2**63 for d in dims):
                raise CompileError(f"Invalid {node.op_type} output dimensions.")
            entries = [v for v in (*graph.output, *graph.value_info) if v.name == name]
            if not entries:
                entries = [graph.value_info.add(name=name)]
            for entry in entries:
                changed |= _resolve_alias(
                    entry, source.tensor_type.elem_type, dims, node.op_type
                )
            types[name] = entries[0].type
    return changed
