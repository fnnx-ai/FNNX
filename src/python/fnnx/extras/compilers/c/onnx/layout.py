"""Exact integer shape equations for runtime layout operands."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

from onnx import GraphProto, NodeProto, TensorProto, TypeProto, helper
from onnx.numpy_helper import to_array

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.loader import normalize_domain
from fnnx.extras.compilers.c.onnx.shapes import (
    _set_tensor_type,
    static_shape,
    tensor_types,
)

# A linear combination of elements of integer tensors. The empty name represents 1.
Element = tuple[str, int]
_Expression = dict[Element, int]
_Vector = list[_Expression]
_ONE = ("", 0)
_MAX_VECTOR = 256


def _constant(value: int) -> _Expression:
    return {_ONE: value} if value else {}


def _combine(left: _Expression, right: _Expression, scale: int) -> _Expression:
    result = left.copy()
    for symbol, coefficient in right.items():
        value = result.get(symbol, 0) + coefficient * scale
        if value:
            result[symbol] = value
        else:
            result.pop(symbol, None)
    return result


def _known(expr: _Expression) -> int | None:
    return expr.get(_ONE, 0) if expr.keys() <= {_ONE} else None


@dataclass
class ShapeEquations:
    types: Mapping[str, TypeProto]
    values: dict[str, _Vector] = field(default_factory=dict)
    shapes: dict[str, _Vector] = field(default_factory=dict)
    maxima: dict[Element, tuple[int, _Expression]] = field(default_factory=dict)
    divisions: dict[Element, _Expression] = field(default_factory=dict)

    @classmethod
    def from_graph(cls, graph: GraphProto) -> ShapeEquations:
        types = tensor_types(graph)
        equations = cls(types)
        for tensor in graph.initializer:
            if (
                tensor.data_type == TensorProto.INT64
                and len(tensor.dims) <= 1
                and math.prod(tensor.dims) <= _MAX_VECTOR
            ):
                equations.values[tensor.name] = [
                    _constant(int(v)) for v in to_array(tensor).reshape(-1)
                ]
        for entry in graph.input:
            shape = static_shape(entry.type)
            if (
                shape is not None
                and len(shape) <= 1
                and entry.type.tensor_type.elem_type == TensorProto.INT64
                and math.prod(shape) <= _MAX_VECTOR
            ):
                equations.values[entry.name] = [
                    {(entry.name, i): 1} for i in range(math.prod(shape))
                ]
        for node in graph.node:
            equations.record(node)
        return equations

    def components(self, name: str) -> list[int | Element | None]:
        result: list[int | Element | None] = []
        for expr in self.values.get(name, []):
            value = _known(expr)
            if value is None and len(expr) == 1 and next(iter(expr.values())) == 1:
                result.append(next(iter(expr)))
            else:
                result.append(value)
        return result

    def constants(self, name: str) -> list[int] | None:
        if name not in self.values:
            return None
        values = [_known(expr) for expr in self.values[name]]
        if None in values:
            return None
        return [v for v in values if v is not None]

    def _binary(
        self, node: NodeProto, index: int, left: _Expression, right: _Expression
    ) -> _Expression:
        key = (node.output[0], index)
        if node.op_type in {"Add", "Sub"}:
            combined = _combine(left, right, 1 if node.op_type == "Add" else -1)
            if len(combined) <= _MAX_VECTOR and all(
                abs(v) < 2**63 for v in combined.values()
            ):
                return combined
        elif node.op_type == "Max":
            for floor, other in ((left, right), (right, left)):
                if (bound := _known(floor)) is not None:
                    self.maxima[key] = (bound, other)
                    break
        elif node.op_type == "Div" and _known(right):
            self.divisions[key] = left
        return {key: 1}

    def _evaluate(self, node: NodeProto, size: int) -> _Vector | None:
        operands = [self.values.get(name) for name in node.input]
        if node.op_type == "Shape" and not node.attribute:
            return self.shapes.get(node.input[0])
        if node.op_type in {"Identity", "Squeeze", "Unsqueeze", "Reshape"}:
            return operands[0]
        if (
            node.op_type == "Slice"
            and operands[0] is not None
            and 3 <= len(node.input) <= 5
        ):
            starts, ends = (self.constants(name) for name in node.input[1:3])
            if (
                starts
                and ends
                and len(starts) == len(ends) == 1
                and self._axes(node, 1) == [0]
                and (
                    len(node.input) < 5
                    or not node.input[4]
                    or self.constants(node.input[4]) == [1]
                )
            ):
                return operands[0][starts[0] : ends[0]]
        if node.op_type == "Concat" and all(
            operand is not None for operand in operands
        ):
            return [
                item for operand in operands if operand is not None for item in operand
            ]
        if len(operands) != 2:
            return None
        left, right = operands
        if left is None or right is None:
            return None
        if node.op_type == "Gather":
            indices = self.constants(node.input[1])
            if indices is not None and all(
                -len(left) <= i < len(left) for i in indices
            ):
                return [left[i] for i in indices]
        if (
            node.op_type in {"Add", "Sub", "Max", "Div"}
            and len(left) in (1, size)
            and len(right) in (1, size)
        ):
            return [
                self._binary(node, i, left[i % len(left)], right[i % len(right)])
                for i in range(size)
            ]
        return None

    def record(self, node: NodeProto) -> None:
        if not node.input or not node.output or normalize_domain(node.domain):
            return
        if node.op_type == "Pad" and len(node.input) >= 2:
            self._pad(node)
        if (
            node.op_type == "Split"
            and (source := self.values.get(node.input[0])) is not None
        ):
            lengths = [static_shape(self.types.get(name)) for name in node.output]
            widths = [
                shape[0] for shape in lengths if shape is not None and len(shape) == 1
            ]
            if len(widths) == len(node.output) and sum(widths) == len(source):
                offset = 0
                for name, width in zip(node.output, widths, strict=True):
                    self.values[name] = source[offset : offset + width]
                    offset += width
                return
        for name in node.output:
            shape = static_shape(self.types.get(name))
            if (
                shape is None
                or len(shape) > 1
                or self.types[name].tensor_type.elem_type != TensorProto.INT64
            ):
                continue
            size = math.prod(shape)
            if size > _MAX_VECTOR:
                continue
            vector = self._evaluate(node, size) if len(node.output) == 1 else None
            self.values[name] = (
                vector
                if vector is not None and len(vector) == size
                else [{(name, i): 1} for i in range(size)]
            )

    def _axes(self, node: NodeProto, rank: int) -> list[int] | None:
        if len(node.input) < 4 or not node.input[3]:
            return list(range(rank))
        axes = self.constants(node.input[3])
        if axes is None or any(not -rank <= axis < rank for axis in axes):
            return None
        axes = [axis % rank for axis in axes]
        return axes if len(set(axes)) == len(axes) else None

    def _pad(self, node: NodeProto) -> None:
        shape = static_shape(self.types.get(node.input[0]))
        pads = self.values.get(node.input[1])
        if (
            shape is None
            or pads is None
            or node.output[0] not in self.types
            or static_shape(self.types.get(node.output[0])) is not None
        ):
            return
        axes = self._axes(node, len(shape))
        if axes is None or len(pads) != 2 * len(axes):
            return
        dims = [_constant(size) for size in shape]
        for i, axis in enumerate(axes):
            total = _combine(pads[i], pads[i + len(axes)], 1)
            dims[axis] = _combine(dims[axis], total, 1)
        self.shapes[node.output[0]] = dims

    def _extent(
        self, dim: _Expression, start: _Expression, end: _Expression, length: int
    ) -> int | None:
        if (known := _known(dim)) is not None:
            return known if known >= 0 else None
        if len(dim) != 1:
            return None
        symbol, factor = next(iter(dim.items()))
        if factor != 1 or symbol not in self.maxima:
            return None
        floor, operand = self.maxima[symbol]

        # If D = max(floor, X) exceeds floor, then D = X. Prove the slice
        # covers [0, D) in that case. Otherwise its length cannot exceed
        # floor, even if its bounds clip or wrap around from negative indices.
        def substitute(expr: _Expression) -> _Expression:
            return _combine(expr, _combine(operand, dim, -1), expr.get(symbol, 0))

        for key in start.keys() | end.keys():
            if key in self.divisions and not substitute(self.divisions[key]):
                start = _combine(start, {key: 1}, -start.get(key, 0))
                end = _combine(end, {key: 1}, -end.get(key, 0))
        if not substitute(start) and substitute(end) == operand:
            return max(floor, length)
        return None

    def constrain_slice(
        self, node: NodeProto, inferred: dict[str, tuple[int, ...]]
    ) -> None:
        if len(node.input) < 3 or not node.output:
            return
        source, result = node.input[0], node.output[0]
        dims = self.shapes.get(source)
        target = self.types.get(result)
        if dims is None or target is None:
            return
        declared = target.tensor_type.shape.dim
        axes = self._axes(node, len(dims))
        starts, ends = (self.values.get(name) for name in node.input[1:3])
        if (
            len(declared) != len(dims)
            or axes is None
            or starts is None
            or ends is None
            or len(axes) != len(starts)
            or len(axes) != len(ends)
        ):
            return
        if (
            len(node.input) > 4
            and node.input[4]
            and self.constants(node.input[4]) != [1] * len(axes)
        ):
            return
        lengths: list[int] = []
        for axis, dim in enumerate(declared):
            length = dim.dim_value if dim.HasField("dim_value") else None
            if length is None and axis not in axes:
                length = _known(dims[axis])
            if length is None or length < 0:
                return
            lengths.append(length)
        padded = list(lengths)
        for i, axis in enumerate(axes):
            size = self._extent(dims[axis], starts[i], ends[i], lengths[axis])
            if size is None:
                return
            padded[axis] = size
        if inferred.setdefault(source, tuple(padded)) != tuple(padded):
            raise CompileError(f"Conflicting padded extents for `{source}`.")
        if static_shape(target) is None:
            inferred[result] = tuple(lengths)


def infer_layouts(graph: GraphProto) -> bool:
    if not any(node.op_type == "Pad" for node in graph.node):
        return False
    equations = ShapeEquations.from_graph(graph)
    types = equations.types
    inferred: dict[str, tuple[int, ...]] = {}
    for node in graph.node:
        if node.op_type == "Slice" and not normalize_domain(node.domain):
            equations.constrain_slice(node, inferred)
    for name, dims in equations.shapes.items():
        sizes = tuple(
            size for d in dims if (size := _known(d)) is not None and size >= 0
        )
        if len(sizes) == len(dims):
            inferred[name] = sizes
    for name, shape in inferred.items():
        _set_tensor_type(
            graph,
            name,
            helper.make_tensor_type_proto(
                types[name].tensor_type.elem_type, list(shape)
            ),
        )
    return bool(inferred)
