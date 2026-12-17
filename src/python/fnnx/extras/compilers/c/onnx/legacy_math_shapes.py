from __future__ import annotations

from collections import defaultdict

from onnx import ModelProto, ValueInfoProto

from fnnx.extras.compilers.c.onnx.loader import normalize_domain
from fnnx.extras.compilers.c.onnx.shapes import (
    _resolve_alias,
    static_shape,
    tensor_types,
)


def infer_legacy_math_shapes(model: ModelProto) -> bool:
    """Recover static results omitted by early schema inference."""
    version = next(
        (i.version for i in model.opset_import if not normalize_domain(i.domain)), 0
    )
    if not 1 <= version < 22:
        return False
    graph = model.graph
    nodes = [
        n
        for n in graph.node
        if n.op_type in {"RNN", "GRU", "LSTM"}
        and not normalize_domain(n.domain)
        and len(n.input) >= 3
    ]
    if not nodes:
        return False
    entries: dict[str, list[ValueInfoProto]] = defaultdict(list)
    for entry in (*graph.output, *graph.value_info):
        entries[entry.name].append(entry)
    types = tensor_types(graph)
    changed = False
    for node in nodes:
        x = types.get(node.input[0])
        source = static_shape(x)
        r = static_shape(types.get(node.input[2]))
        if x is None or source is None or len(source) != 3 or r is None or len(r) != 3:
            continue
        steps, batch, _ = source
        directions, _, hidden = r
        if any(a.name == "layout" and a.i == 1 for a in node.attribute):
            batch, steps, _ = source
            y = (batch, steps, directions, hidden)
            state = (batch, directions, hidden)
        else:
            y = (steps, directions, batch, hidden)
            state = (directions, batch, hidden)
        for i, name in enumerate(node.output):
            if not name:
                continue
            if not entries[name]:
                entries[name].append(graph.value_info.add(name=name))
            for entry in entries[name]:
                changed |= _resolve_alias(
                    entry, x.tensor_type.elem_type, y if i == 0 else state, node.op_type
                )
                types[name] = entry.type
    return changed
