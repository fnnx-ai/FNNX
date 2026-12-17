"""Inline the selected branch of a fixed predicate, preserving runtime captures."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from itertools import count

from onnx import AttributeProto, GraphProto, NodeProto, TensorProto, helper
from onnx.numpy_helper import to_array

from fnnx.extras.compilers.c.onnx.folding import _subgraphs, _unsafe_to_evaluate
from fnnx.extras.compilers.c.onnx.loader import normalize_domain


def _selected(
    node: NodeProto, constants: Mapping[str, TensorProto]
) -> GraphProto | None:
    if node.op_type != "If" or normalize_domain(node.domain) or len(node.input) != 1:
        return None
    condition = constants.get(node.input[0])
    if (
        condition is None
        or condition.data_type != TensorProto.BOOL
        or math.prod(condition.dims) != 1
    ):
        return None
    branches: dict[str, GraphProto] = {
        a.name: a.g for a in node.attribute if a.type == AttributeProto.GRAPH
    }
    if (
        set(branches) != {"then_branch", "else_branch"}
        or len(node.attribute) != 2
        or not node.output
        or not all(node.output)
        or any(
            g.input or g.sparse_initializer or len(g.output) != len(node.output)
            for g in branches.values()
        )
        or _unsafe_to_evaluate(node, inlining=True)
    ):
        return None
    return branches["then_branch" if to_array(condition).item() else "else_branch"]


def graph_names(graph: GraphProto) -> Iterator[str]:
    for entry in (*graph.input, *graph.output, *graph.initializer, *graph.value_info):
        yield entry.name
    for node in graph.node:
        yield from node.input
        yield from node.output
        for nested in _subgraphs(node):
            yield from graph_names(nested)


def _redirect(node: NodeProto, renamed: Mapping[str, str]) -> None:
    for i, name in enumerate(node.input):
        if name in renamed:
            node.input[i] = renamed[name]
    for nested in _subgraphs(node):
        captures = dict(renamed)
        for entry in (*nested.input, *nested.initializer):
            captures.pop(entry.name, None)
        for inner in nested.node:
            _redirect(inner, captures)
            for name in inner.output:
                captures.pop(name, None)
        for output in (*nested.output, *nested.value_info):
            if output.name in captures:
                output.name = captures[output.name]


def inline_constant_branches(graph: GraphProto) -> bool:
    if not any(node.op_type == "If" for node in graph.node):
        return False
    constants = {tensor.name: tensor for tensor in graph.initializer}
    used = set(graph_names(graph))
    fresh = (name for i in count() if (name := f"branch_{i}") not in used)
    result: list[NodeProto] = []
    changed = False
    for node in graph.node:
        branch = _selected(node, constants)
        if branch is None:
            result.append(node)
            continue
        renamed: dict[str, str] = {}
        for tensor in branch.initializer:
            local = graph.initializer.add()
            local.CopyFrom(tensor)
            local.name = renamed[tensor.name] = next(fresh)
        for inner in branch.node:
            lifted = NodeProto()
            lifted.CopyFrom(inner)
            _redirect(lifted, renamed)
            for i, output in enumerate(inner.output):
                if output:
                    lifted.output[i] = renamed[output] = next(fresh)
            result.append(lifted)
        for returned, output in zip(branch.output, node.output, strict=True):
            source = renamed.get(returned.name, returned.name)
            result.append(helper.make_node("Identity", [source], [output]))
        changed = True
    if changed:
        del graph.node[:]
        graph.node.extend(result)
    return changed
