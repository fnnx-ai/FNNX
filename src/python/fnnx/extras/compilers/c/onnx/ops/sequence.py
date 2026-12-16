"""Pack terminal SplitToSequence items and their axis lengths into fixed buffers."""

from __future__ import annotations

import math
from string import Template

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import c_type
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.axes import (
    checked_call,
    kernel_name,
    normalize_axis,
)


_SPLIT_SEQUENCE = Template("""\
static int $name($element* out, const $element* data, const $integer* split,
                 size_t outer, size_t width, size_t inner,
                 int vector, size_t parts, size_t required_width, size_t* lengths)
{
    size_t i, group, offset = 0, index = 0;
    uint64_t stride = 1u;
    if (vector) {
        size_t remaining = width;
        for (i = 0; i < parts; ++i) {
            if (split[i] < 0 || (uint64_t)split[i] > remaining) return 1;
            if (required_width && required_width != (size_t)split[i]) return 1;
            remaining -= (size_t)split[i];
        }
        if (remaining != 0) return 1;
    } else if (split) {
        if (split[0] <= 0) return 1;
        stride = (uint64_t)split[0];
    }
    i = 0;
    while (vector ? i < parts : offset < width) {
        size_t chunk = width - offset;
        if (vector) chunk = (size_t)split[i];
        else if (stride < chunk) chunk = (size_t)stride;
        if (required_width && required_width != chunk) return 1;
        lengths[++i] = chunk;
        if (!chunk) continue;
        for (group = 0; group < outer && inner; ++group) {
            memcpy(out + index, data + (group * width + offset) * inner,
                   chunk * inner * sizeof(*out));
            index += chunk * inner;
        }
        offset += chunk;
    }
    lengths[0] = i;
    return 0;
}""")


def _split_sequence(context: NodeContext) -> NodeEmission:
    data = context.require_input(0)
    split = context.optional_input(1)
    result = context.require_output(0)
    if split is not None and (
        split.elem_type not in (TensorProto.INT32, TensorProto.INT64)
        or len(split.shape) > 1
    ):
        raise CompileError(
            "SplitToSequence expects a scalar or vector of integer lengths."
        )
    if (
        result.length_expr is None
        or result.shape != data.shape
        or len(context.inputs) > 2
    ):
        raise CompileError(
            "SplitToSequence requires a bounded terminal sequence output."
        )
    axis = normalize_axis(context, context.int_attribute("axis"), len(data.shape))
    integer = c_type(split.elem_type) if split else "int64_t"
    element = c_type(data.elem_type)
    name = kernel_name(context, element, integer)
    definition = _SPLIT_SEQUENCE.substitute(name=name, element=element, integer=integer)
    vector = split is not None and len(split.shape) == 1
    args = [
        result.expr,
        data.expr,
        split.expr if split else "NULL",
        str(math.prod(data.shape[:axis])),
        str(data.shape[axis]),
        str(math.prod(data.shape[axis + 1 :])),
        str(int(vector)),
        str(split.elem_count if split else 0),
        str(result.sequence_width or 0),
        result.length_expr,
    ]
    return NodeEmission(
        (CFunction(name, definition),), (checked_call(context, name, args),)
    )


register_kernel("", "SplitToSequence", (11, 24), _split_sequence)
