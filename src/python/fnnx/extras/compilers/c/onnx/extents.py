"""Constrain shared shape operands by the checked dimensions of a Reshape."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from onnx import GraphProto, NodeProto, TensorProto, TypeProto, helper

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.branches import graph_names
from fnnx.extras.compilers.c.onnx.constraints import ExtentChecks, expand_fill
from fnnx.extras.compilers.c.onnx.layout import Element, ShapeEquations
from fnnx.extras.compilers.c.onnx.loader import normalize_domain
from fnnx.extras.compilers.c.onnx.shapes import (
    _POINTWISE_BROADCAST,
    _SAME_SHAPE_AS_FIRST,
    _set_tensor_type,
    static_shape,
)

_Shape = tuple[int | None, ...]
_VIEWS = {"Flatten", "Reshape", "Slice", "Split", "Squeeze", "Transpose", "Unsqueeze"}


def _partial(value: TypeProto | None) -> _Shape:
    if value is None:
        return ()
    return tuple(
        d.dim_value if d.HasField("dim_value") else None
        for d in value.tensor_type.shape.dim
    )


def _positive_inputs(graph: GraphProto, equations: ShapeEquations) -> set[Element]:
    """Which integer elements must be positive for the declared results to be nonempty."""
    required: dict[str, set[Element]] = {}
    shape_sources: dict[str, str] = {}
    for node in graph.node:
        if not node.input or not node.output or normalize_domain(node.domain):
            continue
        op = node.op_type
        needs: set[Element] = set()
        inputs = [required.get(name, set()) for name in node.input]
        if op == "Shape" and not node.attribute:
            shape_sources[node.output[0]] = node.input[0]
        elif op in {"ConstantOfShape", "Expand"}:
            shape = node.input[-1]
            needs.update(
                part for part in equations.components(shape) if isinstance(part, tuple)
            )
            if shape in shape_sources:
                needs.update(required.get(shape_sources[shape], set()))
            if op == "Expand":
                needs.update(inputs[0])
        elif op in _VIEWS or op in _SAME_SHAPE_AS_FIRST:
            needs.update(inputs[0])
        elif op in _POINTWISE_BROADCAST:
            needs.update(*inputs)
        elif op == "GatherElements" and len(inputs) == 2:
            needs.update(inputs[1])
        elif op == "Concat":
            # At least one operand is nonempty, but any of them may have zero width.
            needs.update(set.intersection(*inputs))
        elif op == "MatMul" and len(inputs) == 2:
            left, right = (_partial(equations.types.get(name)) for name in node.input)
            # A zero contracting dimension can produce a nonempty matrix of zeros.
            if (left and left[-1]) or (right and right[-2 if len(right) > 1 else -1]):
                needs.update(*inputs)
        for name in node.output:
            if name:
                required[name] = needs
    positive: set[Element] = set()
    for entry in graph.output:
        shape = static_shape(entry.type)
        if shape is not None and all(shape):
            positive.update(required.get(entry.name, set()))
    return positive


def _backward_shape(
    node: NodeProto, result: _Shape, equations: ShapeEquations
) -> _Shape | None:
    if node.op_type in _SAME_SHAPE_AS_FIRST:
        return result
    if node.op_type == "Transpose":
        permutation = next(
            (list(attr.ints) for attr in node.attribute if attr.name == "perm"),
            list(reversed(range(len(result)))),
        )
        if sorted(permutation) != list(range(len(result))):
            return None
        original: list[int | None] = [None] * len(result)
        for axis, extent in zip(permutation, result, strict=True):
            original[axis] = extent
        return tuple(original)
    if node.op_type in {"Squeeze", "Unsqueeze"}:
        axes = (
            equations.constants(node.input[1])
            if len(node.input) == 2
            else next((list(a.ints) for a in node.attribute if a.name == "axes"), None)
        )
        if axes is None:
            return None
        squeeze = node.op_type == "Squeeze"
        rank = len(result) + (len(axes) if squeeze else 0)
        if any(not -rank <= axis < rank for axis in axes):
            return None
        changed = {axis % rank for axis in axes}
        if len(changed) != len(axes):
            return None
        if not squeeze:
            if any(result[i] not in (1, None) for i in changed):
                return None
            return tuple(d for i, d in enumerate(result) if i not in changed)
        kept = iter(result)
        return tuple(1 if i in changed else next(kept) for i in range(rank))
    if node.op_type == "Slice" and len(node.input) >= 3:
        if len(node.input) >= 4 and node.input[3]:
            sliced = equations.constants(node.input[3])
        else:
            starts = static_shape(equations.types.get(node.input[1]))
            sliced = (
                list(range(starts[0])) if starts and starts[0] <= len(result) else None
            )
        rank = len(result)
        if sliced is not None and all(-rank <= axis < rank for axis in sliced):
            affected = {axis % rank for axis in sliced}
            return tuple(
                None if i in affected else size for i, size in enumerate(result)
            )
    return None


def _constrained_values(
    graph: GraphProto,
    equations: ShapeEquations,
    positive: set[Element],
    inferred: dict[str, tuple[int, ...]],
) -> dict[Element, int]:
    values: dict[Element, int] = {}
    expected: dict[str, _Shape] = {
        entry.name: _partial(entry.type) for entry in graph.output
    }
    for node in reversed(graph.node):
        if not node.input or len(node.output) != 1 or normalize_domain(node.domain):
            continue
        name = node.output[0]
        shape = expected.get(name)
        if not shape:
            continue
        if node.op_type != "Reshape" or len(node.input) != 2:
            target = _backward_shape(node, shape, equations)
            if target:
                expected.setdefault(node.input[0], target)
            continue
        parts = equations.components(node.input[1])
        if len(parts) != len(shape):
            continue
        resolved: list[int] = []
        for part, extent in zip(parts, shape, strict=True):
            if extent is None and isinstance(part, int) and part > 0:
                extent = part
            if extent is None:
                continue
            resolved.append(extent)
            # Zero and -1 may copy or infer a dimension. Only literal positive
            # shape elements can be recovered uniquely from the output.
            if isinstance(part, tuple) and part in positive:
                if extent <= 0 or values.setdefault(part, extent) != extent:
                    raise CompileError(
                        f"Node `{node.name}`: contradictory Reshape dimensions."
                    )
        if (
            len(resolved) == len(shape)
            and name in equations.types
            and static_shape(equations.types.get(name)) is None
        ):
            inferred[name] = tuple(resolved)
    return values


def _shape(
    node: NodeProto, equations: ShapeEquations, values: Mapping[Element, int]
) -> tuple[int, ...] | None:
    if node.op_type == "Range" and len(node.input) == 3:
        if equations.constants(node.input[0]) != [0] or equations.constants(
            node.input[2]
        ) != [1]:
            return None
        parts = equations.components(node.input[1])
        if len(parts) == 1 and isinstance(parts[0], tuple):
            length = values.get(parts[0])
            if length is not None and 0 < length <= 2**24:
                return (length,)
    if node.op_type not in {"Expand", "ConstantOfShape"} or not node.input:
        return None
    parts = equations.components(node.input[-1])
    if not any(isinstance(part, tuple) and part in values for part in parts):
        return None
    target: list[int] = []
    for part in parts:
        size = values.get(part) if isinstance(part, tuple) else part
        if size is None or size < 0:
            return None
        target.append(size)
    if node.op_type == "ConstantOfShape":
        return tuple(target)
    source = static_shape(equations.types.get(node.input[0]))
    if source is not None:
        try:
            return tuple(
                int(size) for size in np.broadcast_shapes(source, tuple(target))
            )
        except ValueError:
            return None
    return None


def _guard_comparisons(
    graph: GraphProto,
    equations: ShapeEquations,
    values: Mapping[Element, int],
    checks: ExtentChecks,
    names: set[str],
) -> bool:
    """Fold comparisons of recovered input elements only behind an entrypoint guard."""
    inputs = {entry.name for entry in graph.input}
    replacements: dict[str, str] = {}
    for node in graph.node:
        if node.op_type not in {
            "Equal",
            "Less",
            "LessOrEqual",
            "Greater",
            "GreaterOrEqual",
        } or normalize_domain(node.domain):
            continue
        for index, name in enumerate(node.input):
            if name in replacements:
                node.input[index] = replacements[name]
                continue
            parts = equations.components(name)
            symbols = [part for part in parts if isinstance(part, tuple)]
            if (
                not symbols
                or None in parts
                or any(part not in values or part[0] not in inputs for part in symbols)
            ):
                continue
            shape = static_shape(equations.types.get(name))
            if shape is None:
                continue
            for symbol in symbols:
                source, offset = symbol
                required = list(
                    checks.get(source, (None,) * len(equations.components(source)))
                )
                if required[offset] not in (None, values[symbol]):
                    raise CompileError(
                        f"Conflicting extent requirements for input `{source}`."
                    )
                required[offset] = values[symbol]
                checks[source] = tuple(required)
            fixed = f"{name}_extent"
            while fixed in names:
                fixed += "_"
            names.add(fixed)
            data = [
                values[part] if isinstance(part, tuple) else part
                for part in parts
                if part is not None
            ]
            graph.initializer.append(
                helper.make_tensor(fixed, TensorProto.INT64, list(shape), data)
            )
            node.input[index] = replacements[name] = fixed
    return bool(replacements)


def constrain_extents(graph: GraphProto, checks: ExtentChecks) -> bool:
    if not any(node.op_type == "Reshape" for node in graph.node) or not any(
        node.op_type in {"ConstantOfShape", "Expand"} for node in graph.node
    ):
        return False
    equations = ShapeEquations.from_graph(graph)
    positive = _positive_inputs(graph, equations)
    if not positive:
        return False
    inferred: dict[str, tuple[int, ...]] = {}
    values = _constrained_values(graph, equations, positive, inferred)
    if not values:
        return False
    names = set(graph_names(graph))
    for node in graph.node:
        if len(node.output) != 1 or normalize_domain(node.domain):
            continue
        name = node.output[0]
        if (
            name not in equations.types
            or static_shape(equations.types[name]) is not None
        ):
            continue
        shape = _shape(node, equations, values)
        if shape is not None:
            if node.op_type == "ConstantOfShape":
                expand_fill(graph, node, names)
            inferred[name] = shape
    for name, shape in inferred.items():
        _set_tensor_type(
            graph,
            name,
            helper.make_tensor_type_proto(
                equations.types[name].tensor_type.elem_type, list(shape)
            ),
        )
    return _guard_comparisons(graph, equations, values, checks, names) or bool(inferred)
