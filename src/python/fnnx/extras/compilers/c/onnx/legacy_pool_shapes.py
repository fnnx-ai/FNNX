"""Derive spatial layouts missing from ONNX's early schemas."""

from __future__ import annotations

import math

from onnx import ModelProto, NodeProto, TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.loader import normalize_domain
from fnnx.extras.compilers.c.onnx.ops.window import pool_positions
from fnnx.extras.compilers.c.onnx.shapes import (
    _resolve_alias,
    static_shape,
    tensor_types,
)


def normalize_pool_pads(model: ModelProto) -> None:
    # Early exporters stored one symmetric pad per spatial axis.
    if model.ir_version not in (1, 2) or any(
        not normalize_domain(o.domain) and o.version not in (1, 2)
        for o in model.opset_import
    ):
        return
    for node in model.graph.node:
        if normalize_domain(node.domain) or node.op_type not in {
            "MaxPool",
            "AveragePool",
        }:
            continue
        attrs = {a.name: a for a in node.attribute}
        pads = attrs.get("pads")
        kernel = attrs.get("kernel_shape")
        if pads is None or kernel is None or len(pads.ints) != len(kernel.ints):
            continue
        if any(p < 0 or p >= k for p, k in zip(pads.ints, kernel.ints)):
            raise CompileError(f"Invalid symmetric padding for `{node.op_type}`.")
        pads.ints.extend(tuple(pads.ints))


def _spatial_shape(node: NodeProto, shape: tuple[int, ...]) -> tuple[int, ...] | None:
    attrs = {a.name: a for a in node.attribute}
    if node.op_type == "Upsample":
        if len(shape) != 4 or "height_scale" not in attrs or "width_scale" not in attrs:
            return None
        height = attrs["height_scale"].f
        width = attrs["width_scale"].f
        if (
            not math.isfinite(height)
            or not math.isfinite(width)
            or min(height, width) < 1
        ):
            return None
        return (*shape[:2], math.floor(shape[2] * height), math.floor(shape[3] * width))
    if node.op_type == "Pad":
        pads = tuple(attrs["paddings"].ints) if "paddings" in attrs else ()
        if len(pads) != 2 * len(shape):
            return None
        return tuple(n + pads[i] + pads[i + len(shape)] for i, n in enumerate(shape))
    if len(shape) < 3:
        return None
    rank = len(shape) - 2
    if node.op_type == "GlobalLpPool":
        return (*shape[:2], *((1,) * rank))
    window = tuple(attrs["kernel_shape"].ints) if "kernel_shape" in attrs else ()
    steps = tuple(attrs["strides"].ints) if "strides" in attrs else (1,) * rank
    dilation = tuple(attrs["dilations"].ints) if "dilations" in attrs else (1,) * rank
    pads = tuple(attrs["pads"].ints) if "pads" in attrs else (0,) * (2 * rank)
    if (
        len(window) != rank
        or len(steps) != rank
        or len(pads) != 2 * rank
        or len(dilation) != rank
        or min(*window, *steps, *dilation) <= 0
    ):
        return None
    if "auto_pad" in attrs and attrs["auto_pad"].s in (b"SAME_UPPER", b"SAME_LOWER"):
        return shape if all(s == 1 for s in steps) else None
    positions = pool_positions(
        shape[2:],
        window,
        dilation,
        steps,
        pads[:rank],
        pads[rank:],
        ceil_mode="ceil_mode" in attrs and attrs["ceil_mode"].i != 0,
    )
    return (*shape[:2], *positions)


def infer_legacy_pool_shapes(model: ModelProto) -> bool:
    opset = next(
        (o.version for o in model.opset_import if not normalize_domain(o.domain)), 0
    )
    if not 1 <= opset <= 6 and not 10 <= opset < 22:
        return False
    graph = model.graph
    types = tensor_types(graph)
    outputs = {v.name: v for v in (*graph.value_info, *graph.output)}
    changed = False
    for node in graph.node:
        if normalize_domain(node.domain) or len(node.input) != 1:
            continue
        # Older shape inference counts a ceil-mode window entirely inside the
        # trailing pad. Both evaluators drop it, as revision 22 made explicit.
        if opset <= 6:
            if node.op_type != "Upsample" and (
                opset != 1 or node.op_type not in {"LpPool", "GlobalLpPool", "Pad"}
            ):
                continue
        elif node.op_type not in {"AveragePool", "MaxPool", "LpPool"} or not any(
            a.name == "ceil_mode" and a.i == 1 for a in node.attribute
        ):
            continue
        source = types.get(node.input[0])
        shape = static_shape(source)
        if source is None or shape is None:
            continue
        result = _spatial_shape(node, shape)
        if result is None or any(n < 0 or n >= 2**63 for n in result):
            continue
        for i, name in enumerate(node.output):
            if not name:
                continue
            item = outputs.get(name)
            if item is None:
                item = graph.value_info.add(name=name)
            dtype = TensorProto.INT64 if i else source.tensor_type.elem_type
            if _resolve_alias(item, dtype, result, node.op_type):
                changed = True
                types[name] = item.type
    return changed
