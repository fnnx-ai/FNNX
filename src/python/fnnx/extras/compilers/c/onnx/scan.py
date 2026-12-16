"""Unroll short, fixed-length batched Scan-8 recurrences into ordinary tensor operations."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from itertools import count

from onnx import (
    AttributeProto,
    GraphProto,
    ModelProto,
    NodeProto,
    TensorProto,
    TypeProto,
    helper,
)

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.folding import NONDETERMINISTIC_OPS, outer_scope_names
from fnnx.extras.compilers.c.onnx.loader import STANDARD_DOMAIN, normalize_domain
from fnnx.extras.compilers.c.onnx.shapes import infer_shapes, static_shape, tensor_types

# Bound the graph duplication before copying any part of the body.
MAX_SCAN_NODES = 1024
MAX_SCAN_BODY_BYTES = 16 * 1024 * 1024


@dataclass
class ScanBudget:
    """Total generated work across scans and repeated inference passes in one graph."""

    nodes: int = 0
    body_bytes: int = 0


@dataclass(frozen=True)
class _Plan:
    body: GraphProto
    states: int
    length: int
    input_directions: tuple[int, ...]
    batch: int


def _plan(
    node: NodeProto, types: Mapping[str, TypeProto], budget: ScanBudget
) -> _Plan | None:
    attrs = {a.name: a for a in node.attribute}
    if "num_scan_inputs" not in attrs or "body" not in attrs:
        return None
    scans = attrs["num_scan_inputs"].i
    inputs = node.input[1:]
    states = len(inputs) - scans
    outputs = len(node.output) - states
    body = attrs["body"].g
    if (
        scans < 1
        or states < 0
        or outputs < 0
        or len(body.input) != len(inputs)
        or len(body.output) != len(node.output)
        or not all(inputs)
        or not all(node.output)
        or body.sparse_initializer
        or {a.name for a in body.input} & {v.name for v in body.initializer}
        or any(n.op_type in NONDETERMINISTIC_OPS for n in body.node)
        or any(
            a.type in (AttributeProto.GRAPH, AttributeProto.GRAPHS)
            for n in body.node
            for a in n.attribute
        )
    ):
        return None

    # Scan-8 reserves input zero for variable sequence lengths, then
    # slices both the states and sequences along their leading batch axis.
    if node.input[0] or set(attrs) - {"directions", "body", "num_scan_inputs"}:
        return None
    directions = (
        tuple(attrs["directions"].ints) if "directions" in attrs else (0,) * scans
    )
    if len(directions) != scans or any(d not in (0, 1) for d in directions):
        return None
    batch = None
    lengths = set()
    for i, name in enumerate(inputs):
        shape = static_shape(types.get(name))
        if not shape or not shape[0] or batch not in (None, shape[0]):
            return None
        batch = shape[0]
        if i >= states:
            if len(shape) < 2:
                return None
            lengths.add(shape[1])
    if batch is None or len(lengths) != 1 or 0 in lengths:
        return None
    length = lengths.pop()
    nodes = length * (scans + len(body.node) + outputs) + states + outputs
    body_bytes = length * sum(n.ByteSize() for n in body.node)
    nodes = batch * (nodes + len(inputs) + len(node.output)) + len(node.output)
    body_bytes = batch * (body_bytes + sum(t.ByteSize() for t in body.initializer))
    if (
        budget.nodes + nodes > MAX_SCAN_NODES
        or budget.body_bytes + body_bytes > MAX_SCAN_BODY_BYTES
    ):
        return None
    budget.nodes += nodes
    budget.body_bytes += body_bytes
    return _Plan(body, states, length, directions, batch)


def _step(
    body: GraphProto,
    bindings: dict[str, str],
    names: Iterator[str],
    nodes: list[NodeProto],
) -> list[str]:
    # Only local definitions get fresh names. Free variables retain the names
    # of their enclosing graph, including runtime tensors captured by the body.
    for original in body.node:
        copy = NodeProto()
        copy.CopyFrom(original)
        if copy.name:
            copy.name = next(names)
        for i, name in enumerate(original.input):
            copy.input[i] = bindings.get(name, name)
        for i, name in enumerate(original.output):
            if name:
                bindings[name] = next(names)
                copy.output[i] = bindings[name]
        nodes.append(copy)
    return [bindings.get(out.name, out.name) for out in body.output]


def _unroll(
    node: NodeProto, plan: _Plan, graph: GraphProto, names: Iterator[str]
) -> tuple[list[NodeProto], list[tuple[str, str]]]:
    constants: dict[str, str] = {}
    for value in plan.body.initializer:
        copied = graph.initializer.add()
        copied.CopyFrom(value)
        copied.name = next(names)
        constants[value.name] = copied.name

    indices: dict[int, str] = {}

    def index(value: int) -> str:
        if value not in indices:
            name = next(names)
            indices[value] = name
            graph.initializer.append(
                helper.make_tensor(name, TensorProto.INT64, [], [value])
            )
        return indices[value]

    nodes: list[NodeProto] = []
    checks: list[tuple[str, str]] = []
    state = list(node.input[: plan.states])
    expected = state.copy()
    columns: list[list[str]] = [[] for _ in node.output[plan.states :]]
    for step in range(plan.length):
        arguments = state.copy()
        for source, reverse in zip(
            node.input[plan.states :],
            plan.input_directions,
            strict=True,
        ):
            current = next(names)
            position = plan.length - 1 - step if reverse else step
            nodes.append(
                helper.make_node("Gather", [source, index(position)], [current], axis=0)
            )
            arguments.append(current)
        bindings = {a.name: v for a, v in zip(plan.body.input, arguments, strict=True)}
        result = _step(plan.body, bindings | constants, names, nodes)
        state = result[: plan.states]
        if step == 0:
            expected.extend(result[plan.states :])
        checks.extend(zip(expected, result, strict=True))
        for column, row in zip(columns, result[plan.states :], strict=True):
            expanded = next(names)
            nodes.append(helper.make_node("Unsqueeze", [row], [expanded], axes=[0]))
            column.append(expanded)

    for value, output in zip(state, node.output[: plan.states], strict=True):
        nodes.append(helper.make_node("Identity", [value], [output]))
    for column, output in zip(columns, node.output[plan.states :], strict=True):
        nodes.append(helper.make_node("Concat", column, [output], axis=0))
    return nodes, checks


def _unroll_batched(
    node: NodeProto, plan: _Plan, graph: GraphProto, names: Iterator[str]
) -> tuple[list[NodeProto], list[tuple[str, str]]]:
    nodes: list[NodeProto] = []
    checks: list[tuple[str, str]] = []
    columns: list[list[str]] = [[] for _ in node.output]
    for batch in range(plan.batch):
        index = next(names)
        graph.initializer.append(
            helper.make_tensor(index, TensorProto.INT64, [], [batch])
        )
        row = NodeProto()
        for source in node.input[1:]:
            name = next(names)
            nodes.append(helper.make_node("Gather", [source, index], [name], axis=0))
            row.input.append(name)
        row.output.extend(next(names) for _ in node.output)
        lowered, comparisons = _unroll(row, plan, graph, names)
        nodes.extend(lowered)
        checks.extend(comparisons)
        for column, current in zip(columns, row.output, strict=True):
            expanded = next(names)
            nodes.append(helper.make_node("Unsqueeze", [current], [expanded], axes=[0]))
            column.append(expanded)
    for column, output in zip(columns, node.output, strict=True):
        nodes.append(helper.make_node("Concat", column, [output], axis=0))
    return nodes, checks


def _check_shapes(model: ModelProto, checks: list[tuple[str, str]]) -> None:
    # Plain unrolled arithmetic could accept a state that grows on every step,
    # even though Scan requires invariant shapes and element types.
    types = tensor_types(infer_shapes(model).graph)
    for first, later in checks:
        shape = static_shape(types.get(first))
        if (
            shape is None
            or shape != static_shape(types.get(later))
            or types[first].tensor_type.elem_type != types[later].tensor_type.elem_type
        ):
            raise CompileError(
                "Scan requires fixed state and per-step output shapes and element types."
            )


def unroll_scans(
    model: ModelProto, opsets: Mapping[str, int], budget: ScanBudget | None = None
) -> bool:
    """Replace each eligible Scan-8 in the outer graph, leaving others for verification."""
    opset = opsets.get(STANDARD_DOMAIN, 0)
    graph = model.graph
    if opset != 8 or not any(n.op_type == "Scan" for n in graph.node):
        return False

    if budget is None:
        budget = ScanBudget()
    types = tensor_types(graph)
    in_scope = {v.name for v in (*graph.input, *graph.initializer)}
    used = set(types)
    for node in graph.node:
        used.update(node.input)
        used.update(node.output)
        used.update(outer_scope_names(node))
        used.add(node.name)
    names = (f"scan_{i}" for i in count() if f"scan_{i}" not in used)
    rebuilt: list[NodeProto] = []
    checks: list[tuple[str, str]] = []
    for node in graph.node:
        plan = None
        if (
            node.op_type == "Scan"
            and normalize_domain(node.domain) == STANDARD_DOMAIN
            and outer_scope_names(node) <= in_scope
        ):
            plan = _plan(node, types, budget)
        if plan is None:
            rebuilt.append(node)
        else:
            lowered, comparisons = _unroll_batched(node, plan, graph, names)
            rebuilt.extend(lowered)
            checks.extend(comparisons)
        in_scope.update(node.output)
    if not checks:
        return False
    del graph.node[:]
    graph.node.extend(rebuilt)
    # The generated Gather indices are initializers without matching inputs.
    model.ir_version = max(4, model.ir_version)
    _check_shapes(model, checks)
    return True
