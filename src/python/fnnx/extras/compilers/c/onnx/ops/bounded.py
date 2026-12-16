"""Selection kernels with a checked capacity and a packed output prefix."""

from __future__ import annotations

import math
from string import Template

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.bounds import selection_shape
from fnnx.extras.compilers.c.onnx.dtypes import c_type, numpy_dtype_name
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.axes import checked_call, kernel_name
from fnnx.extras.compilers.c.onnx.ops.broadcast import extents


_NONZERO = Template("""\
static int $name(int64_t* out, const $element* x, size_t size, size_t rank,
                 const size_t* shape, size_t capacity, size_t* length)
{
    size_t i, k = 0, count = 0;
    for (i = 0; i < size; ++i) count += x[i] != 0;
    if (count > capacity || (!length && count != capacity)) return 1;
    if (length) *length = count;
    for (i = 0; i < size; ++i) {
        size_t axis, index = i;
        if (x[i] == 0) continue;
        for (axis = rank; axis > 0; --axis) {
            out[(axis - 1) * count + k] = (int64_t)(index % shape[axis - 1]);
            index /= shape[axis - 1];
        }
        ++k;
    }
    return 0;
}""")


_COMPRESS = Template("""\
static int $name($element* out, const $element* x, const uint8_t* condition,
                 size_t outer, size_t width, size_t inner, size_t size,
                 size_t capacity, size_t* length)
{
    size_t group, i, j, k = 0, count = 0;
    for (i = 0; i < size; ++i) {
        if (!condition[i]) continue;
        if (i >= width) return 1;
        ++count;
    }
    if (count > capacity || (!length && count != capacity)) return 1;
    if (length) *length = count;
    for (group = 0; group < outer; ++group) {
        for (i = 0; i < size; ++i) {
            if (!condition[i]) continue;
            for (j = 0; j < inner; ++j) {
                out[k++] = x[(group * width + i) * inner + j];
            }
        }
    }
    return 0;
}""")


def _selection(context: NodeContext) -> NodeEmission:
    source = context.require_input(0)
    result = context.require_output(0)
    name = kernel_name(context, numpy_dtype_name(source.elem_type))
    args = [result.expr, source.expr]
    if context.node.op_type == "NonZero":
        template = _NONZERO
        axis = 1
        args.extend(
            [str(source.elem_count), str(len(source.shape)), extents(source.shape)]
        )
    else:
        template = _COMPRESS
        condition = context.require_input(1)
        if condition.elem_type != TensorProto.BOOL:
            raise CompileError(
                f"Node `{context.label}`: Compress requires a boolean condition."
            )
        shape, axis = selection_shape(context.node, source.shape)
        args.extend(
            [
                condition.expr,
                str(math.prod(shape[:axis])),
                str(shape[axis]),
                str(math.prod(shape[axis + 1 :])),
                str(condition.elem_count),
            ]
        )
    args.extend([str(result.shape[axis]), result.length_expr or "NULL"])
    definition = template.substitute(name=name, element=c_type(source.elem_type))
    return NodeEmission(
        (CFunction(name, definition),), (checked_call(context, name, args),)
    )


register_kernel("", "NonZero", (9, 13), _selection)
register_kernel("", "Compress", (9, 11, 28), _selection)
