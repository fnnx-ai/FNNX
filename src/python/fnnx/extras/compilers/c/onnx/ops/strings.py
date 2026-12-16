"""String kernels that return slices of immutable input data."""

from __future__ import annotations

from string import Template

import numpy as np
from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    constant_data,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.axes import (
    checked_call,
    kernel_name,
    verify_shape,
)


_SEPARATOR = Template("""\
static size_t $name(fnnx_string_view x, size_t i, fnnx_string_view delimiter)
{
    size_t left = x.length - i;
    const unsigned char* p = x.data + i;
    if (delimiter.length) {
        return delimiter.length <= left && !memcmp(p, delimiter.data, delimiter.length)
            ? delimiter.length : 0;
    }
    /* UTF-8 encodings of the whitespace characters recognized by str.split(). */
    if ((9 <= p[0] && p[0] <= 13) || (28 <= p[0] && p[0] <= 32)) return 1;
    if (left >= 2 && p[0] == 0xc2 && (p[1] == 0x85 || p[1] == 0xa0)) return 2;
    if (left < 3) return 0;
    if (p[0] == 0xe1 && p[1] == 0x9a && p[2] == 0x80) return 3;
    if (p[0] == 0xe2 && p[1] == 0x80 && ((p[2] >= 0x80 && p[2] <= 0x8a)
        || p[2] == 0xa8 || p[2] == 0xa9 || p[2] == 0xaf)) return 3;
    if (p[0] == 0xe2 && p[1] == 0x81 && p[2] == 0x9f) return 3;
    if (p[0] == 0xe3 && p[1] == 0x80 && p[2] == 0x80) return 3;
    return 0;
}""")


_FIELDS = Template("""\
static size_t $name(fnnx_string_view x, fnnx_string_view delimiter,
                    uint64_t maxsplit, size_t capacity, fnnx_string_view* out)
{
    size_t i = 0, count = 0;
    for (;;) {
        size_t first, step = 0;
        if (!delimiter.length) {
            while (i < x.length && (step = $separator(x, i, delimiter)) != 0) i += step;
            if (i == x.length) break;
        }
        if (count == capacity) return SIZE_MAX;
        first = i;
        if (count < maxsplit) {
            while (i < x.length && (step = $separator(x, i, delimiter)) == 0) ++i;
        } else {
            i = x.length;
        }
        if (out) {
            out[count].data = x.data ? x.data + first : NULL;
            out[count].length = i - first;
        }
        ++count;
        if (i == x.length) break;
        i += step;
    }
    return count;
}""")


_SPLIT = Template("""\
static int $name(fnnx_string_view* out, int64_t* counts, const fnnx_string_view* x,
                 size_t size, size_t capacity, size_t* length,
                 fnnx_string_view delimiter, uint64_t maxsplit)
{
    size_t row, width = 0;
    for (row = 0; row < size; ++row) {
        size_t count = $fields(x[row], delimiter, maxsplit, capacity, NULL);
        if (count == SIZE_MAX) return 1;
        if (count > width) width = count;
    }
    if (!length && width != capacity) return 1;
    if (length) *length = width;
    for (row = 0; row < size; ++row) {
        fnnx_string_view* values = width ? out + row * width : NULL;
        size_t count = $fields(x[row], delimiter, maxsplit, width, values);
        if (count == SIZE_MAX) return 1;
        counts[row] = (int64_t)count;
        for (; count < width; ++count) {
            values[count].data = NULL;
            values[count].length = 0;
        }
    }
    return 0;
}""")


def _string_split(context: NodeContext) -> NodeEmission:
    source = context.require_input(0)
    result = context.require_output(0)
    counts = context.require_output(1)
    if (
        source.elem_type != TensorProto.STRING
        or result.elem_type != TensorProto.STRING
        or counts.elem_type != TensorProto.INT64
        or not result.shape
    ):
        raise CompileError(f"Node `{context.label}`: invalid StringSplit tensors.")
    capacity = result.shape[-1]
    verify_shape(context, result, (*source.shape, capacity))
    verify_shape(context, counts, source.shape)
    maxsplit = context.attribute("maxsplit", None)
    if maxsplit is not None and maxsplit < 0:
        raise CompileError(f"Node `{context.label}`: negative StringSplit maxsplit.")
    try:
        delimiter = context.string_attribute("delimiter").encode("utf-8")
    except UnicodeError as exc:
        raise CompileError(f"Node `{context.label}`: invalid UTF-8 delimiter.") from exc
    table, symbol = constant_data(context, "delimiter", np.array([delimiter], object))
    name = kernel_name(context)
    separator = kernel_name(context, "separator")
    fields = kernel_name(context, "fields")
    args = [
        result.expr,
        counts.expr,
        source.expr,
        str(source.elem_count),
        str(capacity),
        result.length_expr or "NULL",
        f"{symbol}[0]",
        "UINT64_MAX" if maxsplit is None else f"UINT64_C({maxsplit})",
    ]
    return NodeEmission(
        (
            CFunction(separator, _SEPARATOR.substitute(name=separator)),
            CFunction(fields, _FIELDS.substitute(name=fields, separator=separator)),
            CFunction(name, _SPLIT.substitute(name=name, fields=fields)),
        ),
        (checked_call(context, name, args),),
        constants=(table,),
    )


register_kernel("", "StringSplit", (20,), _string_split)
