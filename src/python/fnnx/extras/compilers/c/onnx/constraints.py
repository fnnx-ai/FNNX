"""Recover exact shape parameters from fixed output contracts."""

from __future__ import annotations

from collections.abc import Mapping

from onnx import GraphProto, NodeProto, TensorProto, TypeProto, helper

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.branches import graph_names
from fnnx.extras.compilers.c.onnx.loader import STANDARD_DOMAIN, normalize_domain
from fnnx.extras.compilers.c.onnx.shapes import static_shape, tensor_types

_WINDOWS = {"BlackmanWindow", "HammingWindow", "HannWindow"}


def _extents(
    node: NodeProto, types: Mapping[str, TypeProto]
) -> tuple[int, tuple[int, ...]] | None:
    if normalize_domain(node.domain) != STANDARD_DOMAIN or len(node.output) != 1:
        return None
    shape = static_shape(types.get(node.output[0]))
    if shape is None:
        return None
    if node.op_type in _WINDOWS and len(shape) == 1:
        return 0, shape
    if node.op_type == "CenterCropPad":
        axes = next(
            (a.ints for a in node.attribute if a.name == "axes"), range(len(shape))
        )
        if all(-len(shape) <= axis < len(shape) for axis in axes):
            return 1, tuple(shape[axis] for axis in axes)
    return None


def constrain_inputs(graph: GraphProto) -> dict[str, tuple[int, ...]]:
    """Replace only the constrained operand and retain the original checked input."""
    if not any(
        n.op_type in _WINDOWS or n.op_type in {"CenterCropPad", "ConstantOfShape"}
        for n in graph.node
    ):
        return {}
    inputs = {entry.name for entry in graph.input}
    types = tensor_types(graph)
    names = set(types) | {name for node in graph.node for name in node.output}
    checks: dict[str, tuple[int, ...]] = {}
    for node in graph.node:
        # Broadcast one scalar instead of embedding an entire filled tensor.
        if (
            node.op_type == "ConstantOfShape"
            and normalize_domain(node.domain) == STANDARD_DOMAIN
            and len(node.input) == 1
            and node.input[0] in inputs
        ):
            fill = next((a.t for a in node.attribute if a.name == "value"), None)
            scalar = TensorProto()
            if fill is None:
                scalar.CopyFrom(helper.make_tensor("", TensorProto.FLOAT, [], [0.0]))
            elif list(fill.dims) == [1]:
                scalar.CopyFrom(fill)
                del scalar.dims[:]
            else:
                raise CompileError(
                    f"Node `{node.name}`: expected one ConstantOfShape value."
                )
            scalar.name = "fill"
            while scalar.name in names:
                scalar.name += "_"
            names.add(scalar.name)
            graph.initializer.append(scalar)
            node.CopyFrom(
                helper.make_node(
                    "Expand", [scalar.name, node.input[0]], node.output, name=node.name
                )
            )
            continue
        constraint = _extents(node, types)
        if constraint is None:
            continue
        index, values = constraint
        if index >= len(node.input) or node.input[index] not in inputs:
            continue
        name = node.input[index]
        shape = static_shape(types[name])
        dtype = types[name].tensor_type.elem_type
        expected = () if node.op_type in _WINDOWS else (len(values),)
        if shape != expected or dtype not in (TensorProto.INT32, TensorProto.INT64):
            continue
        if checks.setdefault(name, values) != values:
            raise CompileError(f"Conflicting extent requirements for input `{name}`.")
        fixed = f"{name}_extent"
        while fixed in names:
            fixed += "_"
        names.add(fixed)
        graph.initializer.append(helper.make_tensor(fixed, dtype, expected, values))
        node.input[index] = fixed
    return checks


def scalarize_ranges(graph: GraphProto) -> bool:
    """Some ONNX functions use a one-element Split result as a Range operand."""
    if not any(node.op_type == "Range" for node in graph.node):
        return False
    types = tensor_types(graph)
    produced = {name for node in graph.node for name in node.output if name}
    used = set(graph_names(graph))
    scalars: dict[str, str] = {}
    nodes: list[NodeProto] = []
    for node in graph.node:
        if node.op_type == "Range" and not normalize_domain(node.domain):
            for i, name in enumerate(node.input):
                if name not in produced or static_shape(types.get(name)) != (1,):
                    continue
                if name not in scalars:
                    scalar = f"{name}_scalar"
                    while scalar in used:
                        scalar += "_"
                    scalars[name] = scalar
                    used.add(scalar)
                    nodes.append(helper.make_node("Squeeze", [name], [scalar]))
                node.input[i] = scalars[name]
        nodes.append(node)
    if scalars:
        del graph.node[:]
        graph.node.extend(nodes)
    return bool(scalars)
