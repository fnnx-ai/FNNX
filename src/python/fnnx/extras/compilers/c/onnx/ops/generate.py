"""The ops whose result is a function of its own coordinates.

OneHot, EyeLike and Trilu each decide an element from where it sits: whether the coordinate
along one axis is the index an operand names, whether two coordinates are a fixed distance
apart, whether one is above the other. ReverseSequence is the same idea one step on — the
coordinate along the time axis is mapped to another coordinate, per row, by a length the
caller supplies. None of them needs an index into a buffer, only the loop that produces the
coordinates, so each is one kernel over the result's own shape.

Constant ranges fold into initializers. A runtime Range must match a statically declared
output length before it can populate that buffer.
"""

from __future__ import annotations

import math
from string import Template

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import (
    FLOAT_TYPES,
    HALF_TYPES,
    UNSIGNED_TYPES,
    c_type,
    numpy_dtype_name,
)
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.axes import (
    call_kernel,
    checked_call,
    kernel_name,
    normalize_axis,
    verify_shape,
)
from fnnx.extras.compilers.c.onnx.ops.broadcast import expand, math_suffix
from fnnx.extras.compilers.c.onnx.ops.low_precision import Conversions
from fnnx.extras.compilers.c.onnx.ops.shape_checks import axis_extent

# OneHot-11 introduced negative indices. Revision 28 adds bfloat16 values.
_ONE_HOT_VERSIONS = (9, 11, 28)
_EYE_LIKE_VERSIONS = (9, 22)
_TRILU_VERSIONS = (14,)
_REVERSE_SEQUENCE_VERSIONS = (10, 28)

_ONE_HOT_TEMPLATE = Template("""\
static void $name(
    $element* out,
    const $index* indices,
    const $element* values,
    size_t outer,
    size_t depth,
    size_t inner)
{
    size_t before, position, after;
    for (before = 0; before < outer; ++before) {
        for (position = 0; position < depth; ++position) {
            for (after = 0; after < inner; ++after) {
                const size_t folded = $fold($read, depth);
                out[(before * depth + position) * inner + after] =
                    (folded == position) ? values[1] : values[0];
            }
        }
    }
}""")

_EYE_LIKE_TEMPLATE = Template("""\
static void $name($element* out, size_t rows, size_t columns, int64_t offset)
{
    size_t row, column;
    for (row = 0; row < rows; ++row) {
        for (column = 0; column < columns; ++column) {
            out[row * columns + column] =
                ((int64_t)column - (int64_t)row == offset) ? $one : $zero;
        }
    }
}""")

_TRILU_TEMPLATE = Template("""\
static void $name(
    $element* out,
    const $element* in,
    size_t batch,
    size_t rows,
    size_t columns,
    int64_t offset)
{
    size_t matrix, row, column;
    for (matrix = 0; matrix < batch; ++matrix) {
        for (row = 0; row < rows; ++row) {
            for (column = 0; column < columns; ++column) {
                const size_t position = (matrix * rows + row) * columns + column;
                out[position] =
                    ((int64_t)column - (int64_t)row $keep offset) ? in[position] : $zero;
            }
        }
    }
}""")

_REVERSE_SEQUENCE_TEMPLATE = Template("""\
static int $name(
    $element* out,
    const $element* in,
    const int64_t* lengths,
    size_t batch,
    size_t time,
    size_t inner,
    size_t batch_stride,
    size_t time_stride)
{
    size_t row, step;
    for (row = 0; row < batch; ++row) {
        const int64_t length = lengths[row];
        if (length < $minimum || (uint64_t)length > time) {
            return 1;
        }
        for (step = 0; step < time; ++step) {
            const size_t source =
                (step < (size_t)length) ? (size_t)length - 1 - step : step;
            memcpy(
                out + row * batch_stride + step * time_stride,
                in + row * batch_stride + source * time_stride,
                inner * sizeof(*out));
        }
    }
    return 0;
}""")


# Range-11 casts the distance and stride to float32 before computing the
# loop count. Accept exact integer progressions where both ways to count agree.
_LEGACY_INTEGER_GUARD = """\
    if (distance > 16777216u || step > 16777216u ||
        ceilf((float)distance / (float)step) != (double)count) return 1;
"""
_LEGACY_FLOAT_GUARD = """\
    if (fabs(start) > 0x1p24 || fabs(limit) > 0x1p24 || fabs(delta) > 0x1p24 ||
        trunc(start) != start || trunc(limit) != limit || trunc(delta) != delta ||
        fabs(distance) > 0x1p24 ||
        ceilf((float)distance / (float)delta) != (double)count) return 1;
"""


_INTEGER_RANGE = Template("""\
static int $name(
    $type* out, $type start, $type limit, $type delta, size_t count)
{
    size_t i;
    uint64_t distance, step;
    if (delta == 0) return 1;
    if (delta > 0 ? start >= limit : start <= limit) return count != 0;
    /* Unsigned differences cover the entire span of int64, including INT64_MIN. */
    distance = delta > 0 ? (uint64_t)limit - (uint64_t)start
                         : (uint64_t)start - (uint64_t)limit;
    step = delta > 0 ? (uint64_t)delta : 0u - (uint64_t)delta;
${guard}    if (distance / step + (distance % step != 0) != count) return 1;
    for (i = 0; i < count; ++i) {
        out[i] = start;
        if (i + 1 < count) start += delta;
    }
    return 0;
}""")


_FLOAT_RANGE = Template("""\
static int $name(
    $type* out, $compute start, $compute limit, $compute delta, size_t count)
{
    size_t i;
    double distance;
    if (!isfinite(start) || !isfinite(limit) || !isfinite(delta) || delta == 0)
        return 1;
    if (delta > 0 ? start >= limit : start <= limit) return count != 0;
    distance = fma(-1.0, start, limit);
    if (!isfinite(distance) || count == 0) return 1;
${guard}    /* Bound the quotient before division, then compare without an integer cast. */
    if (fabs(delta) < 1.0 && fabs(distance) > fabs(delta) * ((double)count + 1.0))
        return 1;
    if (fabs(distance) <= fabs(delta) ? count != 1
                                     : ceil(distance / delta) != (double)count) return 1;
    for (i = 0; i < count; ++i) {
        const $compute value = i == 0 ? start : fma$f(($compute)i, delta, start);
        out[i] = $store;
    }
    return 0;
}""")


def _range(context: NodeContext) -> NodeEmission:
    result = context.require_output(0)
    inputs = [context.require_input(i) for i in range(3)]
    elem_type = result.elem_type
    label = f"Node `{context.label}`: `Range`"
    if len(result.shape) != 1 or any(
        ref.shape or ref.elem_type != elem_type for ref in inputs
    ):
        raise CompileError(
            f"{label} requires scalar bounds and a vector of the same type."
        )
    conversions = Conversions(context.prefix)
    legacy = context.since_version == 11
    if elem_type in HALF_TYPES or elem_type in FLOAT_TYPES:
        if legacy and result.elem_count:
            for index in range(len(inputs)):
                bound = context.constant_input(index)
                if bound is None:
                    continue
                value = float(bound.item())
                if not value.is_integer() or abs(value) > 2**24:
                    raise CompileError(
                        f"{label} at revision 11 requires exact integer bounds and stride."
                    )
        stash = TensorProto.FLOAT if legacy else context.int_attribute("stash_type")
        if stash not in FLOAT_TYPES:
            raise CompileError(f"{label} requires a float or double `stash_type`.")
        if result.elem_count >= 2**53:
            raise CompileError(f"{label} length exceeds exact double precision.")
        compute = stash if elem_type in HALF_TYPES else TensorProto.DOUBLE
        name = kernel_name(context, numpy_dtype_name(elem_type), c_type(compute))
        definition = _FLOAT_RANGE.substitute(
            name=name,
            type=c_type(elem_type),
            compute=c_type(compute),
            guard=_LEGACY_FLOAT_GUARD if legacy else "",
            f=math_suffix(compute),
            store=conversions.write(elem_type, "value"),
        )
    elif elem_type in (TensorProto.INT16, TensorProto.INT32, TensorProto.INT64):
        name = kernel_name(context, c_type(elem_type))
        guard = _LEGACY_INTEGER_GUARD if legacy else ""
        if legacy and elem_type == TensorProto.INT16:
            guard += "    if (distance > (delta > 0 ? 32767u : 32768u)) return 1;\n"
        definition = _INTEGER_RANGE.substitute(
            name=name, type=c_type(elem_type), guard=guard
        )
    else:
        raise CompileError(f"{label} requires a floating or signed integer type.")
    arguments = [
        result.expr,
        *(conversions.read(elem_type, f"({ref.expr})[0]") for ref in inputs),
        f"{result.elem_count}u",
    ]
    return NodeEmission(
        functions=(*conversions.helpers, CFunction(name, definition)),
        statements=(checked_call(context, name, arguments),),
    )


def _one_hot(context: NodeContext) -> NodeEmission:
    """OneHot: the depth axis set at the position each index names, elsewhere the off value.

    A runtime depth must match the declared output extent after conversion to int64.
    """
    indices = context.require_input(0)
    values = context.require_input(2)
    result = context.require_output(0)
    rank = len(indices.shape)
    axis = normalize_axis(context, context.int_attribute("axis"), rank + 1)
    conversions = Conversions(context.prefix)
    depth, checks = axis_extent(context, axis, conversions)
    verify_shape(context, result, (*indices.shape[:axis], depth, *indices.shape[axis:]))
    if values.elem_count != 2:
        raise CompileError(
            f"Node `{context.label}`: `OneHot` takes its off and on values from "
            f"`{values.name}`, which holds {values.elem_count}; ONNX defines it as two."
        )
    if result.elem_count == 0:
        return NodeEmission(functions=tuple(conversions.helpers), statements=checks)

    fold = _fold(context, indices.elem_type)
    read = conversions.read(indices.elem_type, "indices[before * inner + after]")
    name = kernel_name(
        context, c_type(result.elem_type), numpy_dtype_name(indices.elem_type)
    )
    return NodeEmission(
        functions=(
            *conversions.helpers,
            fold,
            CFunction(
                name,
                _ONE_HOT_TEMPLATE.substitute(
                    name=name,
                    element=c_type(result.elem_type),
                    index=c_type(indices.elem_type),
                    fold=fold.name,
                    read=read,
                ),
            ),
        ),
        statements=checks
        + (
            call_kernel(
                name,
                [
                    result.expr,
                    indices.expr,
                    values.expr,
                    f"{math.prod(indices.shape[:axis])}u",
                    f"{depth}u",
                    f"{math.prod(indices.shape[axis:])}u",
                ],
            ),
        ),
    )


def _fold(context: NodeContext, elem_type: int) -> CFunction:
    """Map valid negative indices once. Depth is the unmatched sentinel."""
    floating = elem_type in FLOAT_TYPES | HALF_TYPES
    element = "double" if floating else c_type(elem_type)
    name = f"{context.prefix}_onehot_fold_{element}"
    lines = [f"static size_t {name}({element} value, size_t depth)", "{"]
    if floating:
        # Cast to int64 only where defined. Truncate before testing the sign
        # so indices between -1 and 0 select class zero in every revision.
        lines += [
            "    if (!isfinite(value) || value < -0x1p63 || value >= 0x1p63) return depth;",
            "    value = trunc(value);",
        ]
    if elem_type not in UNSIGNED_TYPES:
        if context.since_version >= 11:
            lines += [
                "    if (value < 0) {",
                "        const uint64_t distance = 0u - (uint64_t)(int64_t)value;",
                "        return distance <= depth ? depth - (size_t)distance : depth;",
                "    }",
            ]
        else:
            lines.append("    if (value < 0) return depth;")
    lines += ["    return (uint64_t)value < depth ? (size_t)value : depth;", "}"]
    return CFunction(name, "\n".join(lines))


def _eye_like(context: NodeContext) -> NodeEmission:
    """EyeLike: ones on one diagonal of a matrix the operand's shape describes.

    Nothing of the operand but its shape is read, which is why the operand itself does not
    appear in the emitted call at all.
    """
    source = context.require_input(0)
    result = context.require_output(0)
    if len(source.shape) != 2:
        raise CompileError(
            f"Node `{context.label}`: `EyeLike` takes the shape of `{source.name}`, which "
            f"is {list(source.shape)}; ONNX defines the op over 2-D tensors."
        )
    verify_shape(context, result, source.shape)
    if result.elem_count == 0:
        return NodeEmission(functions=(), statements=())

    rows, columns = result.shape
    name = kernel_name(context, c_type(result.elem_type))
    return NodeEmission(
        functions=(
            CFunction(
                name,
                _EYE_LIKE_TEMPLATE.substitute(
                    name=name,
                    element=c_type(result.elem_type),
                    one=expand("$one", result.elem_type),
                    zero=expand("$zero", result.elem_type),
                ),
            ),
        ),
        statements=(
            call_kernel(
                name,
                [
                    result.expr,
                    f"{rows}u",
                    f"{columns}u",
                    str(context.int_attribute("k")),
                ],
            ),
        ),
    )


def _trilu(context: NodeContext) -> NodeEmission:
    """Trilu: one triangle of each matrix kept, the other zeroed.

    The diagonal to cut along is an operand, and one that decides nothing about any shape,
    so a graph computing it at run time still compiles: the kernel reads it as a value.
    """
    source = context.require_input(0)
    result = context.require_output(0)
    if len(source.shape) < 2:
        raise CompileError(
            f"Node `{context.label}`: `Trilu` cuts each matrix of `{source.name}`, which "
            f"has shape {list(source.shape)}; ONNX defines the op from rank 2 up."
        )
    verify_shape(context, result, source.shape)
    if result.elem_count == 0:
        return NodeEmission(functions=(), statements=())

    upper = bool(context.int_attribute("upper"))
    rows, columns = source.shape[-2:]
    name = kernel_name(context, "upper" if upper else "lower", c_type(result.elem_type))
    return NodeEmission(
        functions=(
            CFunction(
                name,
                _TRILU_TEMPLATE.substitute(
                    name=name,
                    element=c_type(result.elem_type),
                    keep=">=" if upper else "<=",
                    zero=expand("$zero", result.elem_type),
                ),
            ),
        ),
        statements=(
            call_kernel(
                name,
                [
                    result.expr,
                    source.expr,
                    f"{math.prod(source.shape[:-2])}u",
                    f"{rows}u",
                    f"{columns}u",
                    _offset(context),
                ],
            ),
        ),
    )


def _offset(context: NodeContext) -> str:
    """Which diagonal Trilu cuts along, as a C expression of type `int64_t`."""
    operand = context.optional_input(1)
    if operand is None:
        return "0"
    if operand.elem_count != 1:
        raise CompileError(
            f"Node `{context.label}`: `Trilu` takes the diagonal from `{operand.name}`, "
            f"which holds {operand.elem_count} values; ONNX defines it as a single one."
        )
    return f"{operand.expr}[0]"


def _reverse_sequence(context: NodeContext) -> NodeEmission:
    """ReverseSequence: the first `sequence_lens[b]` steps of each batch reversed.

    The lengths are values, not shapes, so they are read at run time — and validated there:
    ONNX defines them only within the time axis, and a longer one would read past the buffer.
    """
    source = context.require_input(0)
    lengths = context.require_input(1)
    result = context.require_output(0)
    rank = len(source.shape)
    if rank < 2:
        raise CompileError(
            f"Node `{context.label}`: `ReverseSequence` reverses along the time axis of "
            f"`{source.name}`, which has shape {list(source.shape)}; ONNX defines the op "
            "from rank 2 up."
        )
    batch_axis = context.int_attribute("batch_axis")
    time_axis = context.int_attribute("time_axis")
    if {batch_axis, time_axis} != {0, 1}:
        raise CompileError(
            f"Node `{context.label}`: `ReverseSequence` runs over batch axis {batch_axis} "
            f"and time axis {time_axis}; ONNX defines the two as 0 and 1 in either order."
        )
    verify_shape(context, result, source.shape)
    batch = source.shape[batch_axis]
    if lengths.shape != (batch,):
        raise CompileError(
            f"Node `{context.label}`: `ReverseSequence` takes its lengths from "
            f"`{lengths.name}` of shape {list(lengths.shape)}; ONNX defines one per batch, "
            f"of which axis {batch_axis} of `{source.name}` has {batch}."
        )
    if result.elem_count == 0:
        return NodeEmission(functions=(), statements=())

    inner = math.prod(source.shape[2:])
    strides = (source.shape[1] * inner, inner)
    name = kernel_name(context, c_type(result.elem_type))
    return NodeEmission(
        functions=(
            CFunction(
                name,
                _REVERSE_SEQUENCE_TEMPLATE.substitute(
                    name=name,
                    element=c_type(result.elem_type),
                    minimum=0 if context.since_version >= 28 else 1,
                ),
            ),
        ),
        statements=(
            checked_call(
                context,
                name,
                [
                    result.expr,
                    source.expr,
                    lengths.expr,
                    f"{batch}u",
                    f"{source.shape[time_axis]}u",
                    f"{inner}u",
                    f"{strides[batch_axis]}u",
                    f"{strides[time_axis]}u",
                ],
            ),
        ),
    )


register_kernel("", "Range", (11, 27), _range)
register_kernel("", "OneHot", _ONE_HOT_VERSIONS, _one_hot)
register_kernel("", "EyeLike", _EYE_LIKE_VERSIONS, _eye_like)
register_kernel("", "Trilu", _TRILU_VERSIONS, _trilu)
register_kernel("", "ReverseSequence", _REVERSE_SEQUENCE_VERSIONS, _reverse_sequence)
