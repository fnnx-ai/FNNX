"""String kernels that return slices of immutable input data."""

from __future__ import annotations

from string import Template

import numpy as np
from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    ConstantData,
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


_ASCII_CASE = Template("""\
static unsigned char $name(unsigned char c, int action)
{
    if (action > 0 && c >= 97 && c <= 122) return (unsigned char)(c - 32);
    if (action < 0 && c >= 65 && c <= 90) return (unsigned char)(c + 32);
    return c;
}""")


_KEEP = Template("""\
static int $name(fnnx_string_view x, const fnnx_string_view* stops, size_t count,
                 int sensitive)
{
    size_t i, j;
    for (i = 0; i < count; ++i) {
        if (stops[i].length != x.length) continue;
        for (j = 0; j < x.length; ++j) {
            unsigned char a = x.data[j], b = stops[i].data[j];
            if (sensitive ? a != b : $convert(a, -1) != $convert(b, -1)) break;
        }
        if (j == x.length) return 0;
    }
    return 1;
}""")


_NORMALIZE = Template("""\
static int $name(fnnx_string_view* out, const fnnx_string_view* x,
                 size_t count, size_t capacity, int variable, size_t* length,
                 const fnnx_string_view* stops, size_t stop_count, int sensitive,
                 int action, unsigned char* bytes, size_t available, size_t* required,
                 int query)
{
    size_t i, j, kept = 0, total = 0, index = 0;
    for (i = 0; i < count; ++i) {
        for (j = 0; j < x[i].length; ++j) {
            if (x[i].data[j] > 127) return 1;
        }
        if (!$keep(x[i], stops, stop_count, sensitive)) continue;
        if (x[i].length > SIZE_MAX - total) return 1;
        total += x[i].length;
        ++kept;
    }
    if (!kept) kept = 1;
    if (kept > capacity || (!variable && kept != capacity)) return 1;
    if (bytes && available < total) return 1;
    if (required) *required = total;
    if (query) return 0;
    if (length) *length = kept;
    for (i = 0; i < count; ++i) {
        if (!$keep(x[i], stops, stop_count, sensitive)) continue;
        out[index] = x[i];
        if (action) {
            out[index].data = x[i].length ? bytes : NULL;
            for (j = 0; j < x[i].length; ++j) *bytes++ = $convert(x[i].data[j], action);
        }
        ++index;
    }
    if (!index) {
        out[0].data = NULL;
        out[0].length = 0;
    }
    return 0;
}""")


def _string_normalizer(context: NodeContext) -> NodeEmission:
    source = context.require_input(0)
    result = context.require_output(0)
    if (
        source.elem_type != TensorProto.STRING
        or result.elem_type != TensorProto.STRING
        or (
            len(source.shape) != 1
            and not (len(source.shape) == 2 and source.shape[0] == 1)
        )
        or not result.shape
        or result.shape[-1] < 1
    ):
        raise CompileError(f"Node `{context.label}`: invalid StringNormalizer tensor.")
    verify_shape(context, result, (*source.shape[:-1], result.shape[-1]))
    actions = {b"NONE": 0, b"UPPER": 1, b"LOWER": -1}
    action = actions.get(context.attribute("case_change_action", b"NONE"))
    buffer = result.string_buffer
    if action is None or bool(action) != bool(buffer):
        raise CompileError(
            f"Node `{context.label}`: unsupported StringNormalizer case change."
        )
    if context.attribute("locale", b"") not in (b"", b"C", b"en_US", b"en_US.UTF-8"):
        raise CompileError(
            f"Node `{context.label}`: unsupported StringNormalizer locale."
        )
    sensitive = context.int_attribute("is_case_sensitive")
    if sensitive not in (0, 1):
        raise CompileError(f"Node `{context.label}`: invalid is_case_sensitive.")
    stops = context.attribute("stopwords", ())
    if any(not word.isascii() for word in stops):
        raise CompileError(
            f"Node `{context.label}`: StringNormalizer requires ASCII stopwords."
        )
    name = kernel_name(context)
    convert = kernel_name(context, "case")
    keep = kernel_name(context, "keep")
    symbol = "NULL"
    constants: tuple[ConstantData, ...] = ()
    if stops:
        table, symbol = constant_data(context, "stops", np.array(stops, object))
        constants = (table,)
    args = [
        result.expr,
        source.expr,
        str(source.elem_count),
        str(result.elem_count),
        str(int(result.length_expr is not None)),
        result.length_expr or "NULL",
        symbol,
        str(len(stops)),
        str(sensitive),
        str(action),
        f"{buffer[0]}->data" if buffer else "NULL",
        f"{buffer[0]}->capacity" if buffer else "0",
        f"&{buffer[1]}" if buffer else "NULL",
    ]
    return NodeEmission(
        (
            CFunction(convert, _ASCII_CASE.substitute(name=convert)),
            CFunction(keep, _KEEP.substitute(name=keep, convert=convert)),
            CFunction(
                name, _NORMALIZE.substitute(name=name, keep=keep, convert=convert)
            ),
        ),
        (checked_call(context, name, [*args, "0"]),),
        constants=constants,
        prechecks=(checked_call(context, name, [*args, "1"]),) if buffer else (),
    )


register_kernel("", "StringNormalizer", (10,), _string_normalizer)
