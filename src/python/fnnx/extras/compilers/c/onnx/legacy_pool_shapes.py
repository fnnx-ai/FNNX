"""Derive spatial layouts missing from ONNX's early schemas."""

from __future__ import annotations

from onnx import ModelProto, NodeProto

from fnnx.extras.compilers.c.onnx.loader import STANDARD_DOMAIN, normalize_domain
from fnnx.extras.compilers.c.onnx.shapes import (
    _resolve_alias,
    static_shape,
    tensor_types,
)


def _spatial_shape(node: NodeProto, shape: tuple[int, ...]) -> tuple[int, ...] | None:
    if len(shape) < 3:
        return None
    rank = len(shape) - 2
    if node.op_type == "GlobalLpPool":
        return (*shape[:2], *((1,) * rank))
    attrs = {a.name: a for a in node.attribute}
    window = tuple(attrs["kernel_shape"].ints) if "kernel_shape" in attrs else ()
    steps = tuple(attrs["strides"].ints) if "strides" in attrs else (1,) * rank
    pads = tuple(attrs["pads"].ints) if "pads" in attrs else (0,) * (2 * rank)
    if (
        len(window) != rank
        or len(steps) != rank
        or len(pads) != 2 * rank
        or min(*window, *steps) <= 0
    ):
        return None
    if "auto_pad" in attrs and attrs["auto_pad"].s in (b"SAME_UPPER", b"SAME_LOWER"):
        return shape if all(s == 1 for s in steps) else None
    return (
        *shape[:2],
        *(
            (n + pads[i] + pads[i + rank] - window[i]) // steps[i] + 1
            for i, n in enumerate(shape[2:])
        ),
    )


def infer_legacy_pool_shapes(model: ModelProto) -> bool:
    opset = next(
        (o.version for o in model.opset_import if not normalize_domain(o.domain)), 0
    )
    if opset != 1:
        return False
    graph = model.graph
    types = tensor_types(graph)
    outputs = {v.name: v for v in (*graph.value_info, *graph.output)}
    changed = False
    for node in graph.node:
        if (
            normalize_domain(node.domain) != STANDARD_DOMAIN
            or node.op_type not in {"LpPool", "GlobalLpPool"}
            or len(node.input) != 1
            or len(node.output) != 1
        ):
            continue
        name = node.output[0]
        source = types.get(node.input[0])
        shape = static_shape(source)
        if source is None or shape is None:
            continue
        result = _spatial_shape(node, shape)
        if result is None or any(n < 0 for n in result):
            continue
        item = outputs.get(name)
        if item is None:
            item = graph.value_info.add(name=name)
        if _resolve_alias(item, source.tensor_type.elem_type, result, node.op_type):
            changed = True
            types[name] = item.type
    return changed
