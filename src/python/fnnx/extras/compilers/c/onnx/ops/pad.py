"""Pad: the operand placed inside a larger result, and what fills the rest of it.

Every mode is the same walk — each element of the result maps to the coordinate `i - begin`
of the operand along each axis — and they differ only in what that means once the coordinate
leaves the operand: a constant value, the nearest edge, the reflection back inside, or the
wrap around to the other end. Negative pads crop the input before positive pads are
applied. Runtime operands must produce exactly the declared output shape.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from string import Template

import numpy as np
from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import c_type
from fnnx.extras.compilers.c.onnx.emit import scalar_literal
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
    normalize_axes,
    normalize_axis,
    row_major_strides,
    verify_shape,
)
from fnnx.extras.compilers.c.onnx.ops.broadcast import extents
from fnnx.extras.compilers.c.onnx.ops.window import verify_spatial_schema

# Pad-1 spells the attribute paddings. Pad-2 renamed it and defined cropping.
_ATTRIBUTE_VERSIONS = (2,)
_OPERAND_VERSIONS = (11, 13, 18, 19, 21, 23, 24, 25)

# What each mode does with a coordinate that falls outside the operand. `constant` is not
# here: it reads nothing at all, so it is a template of its own.
_MAPPINGS = {
    "edge": """\
            if (coordinate < 0) {
                coordinate = 0;
            } else if (coordinate >= extent) {
                coordinate = extent - 1;
            }""",
    "reflect": """\
            if (extent > 1) {
                const uint64_t period = 2 * (uint64_t)(extent - 1);
                const uint64_t distance = (uint64_t)(coordinate < 0 ? -coordinate : coordinate);
                const uint64_t offset = distance % period;
                coordinate = (int64_t)(offset < (uint64_t)extent ? offset : period - offset);
            } else {
                coordinate = 0;
            }""",
    "wrap": """\
            coordinate %= extent;
            if (coordinate < 0) {
                coordinate += extent;
            }""",
}

_CONSTANT_TEMPLATE = Template("""\
static void $name(
    $element* out,
    const $element* in,
    $element value,
    size_t count,
    int rank,
    const size_t* shape,
    const size_t* limits,
    const size_t* pads,
    const size_t* strides)
{
    size_t index;
    for (index = 0; index < count; ++index) {
        size_t remainder = index;
        size_t source = 0;
        int inside = 1;
        int axis;
        for (axis = rank - 1; axis >= 0; --axis) {
            const int64_t coordinate =
                (int64_t)(remainder % shape[axis]) - (int64_t)pads[axis];
            remainder /= shape[axis];
            if (coordinate < 0 || coordinate >= (int64_t)limits[axis]) {
                inside = 0;
            } else {
                source += (size_t)coordinate * strides[axis];
            }
        }
        out[index] = inside ? in[source] : value;
    }
}""")

_MAPPED_TEMPLATE = Template("""\
static void $name(
    $element* out,
    const $element* in,
    size_t count,
    int rank,
    const size_t* shape,
    const size_t* limits,
    const size_t* pads,
    const size_t* strides)
{
    size_t index;
    for (index = 0; index < count; ++index) {
        size_t remainder = index;
        size_t source = 0;
        int axis;
        for (axis = rank - 1; axis >= 0; --axis) {
            const int64_t extent = (int64_t)limits[axis];
            int64_t coordinate = (int64_t)(remainder % shape[axis]) - (int64_t)pads[axis];
            remainder /= shape[axis];
$mapping
            source += (size_t)coordinate * strides[axis];
        }
        out[index] = in[source];
    }
}""")


_RUNTIME_PAD = Template("""\
static int $name(
    $element* out,
    const $element* in,
    ${fill_parameter}const int64_t* pads,
    const $index* axes,
    int axis_count,
    size_t count,
    const size_t* shape,
    const size_t* input_shape,
    const size_t* strides)
{
    size_t begins[$rank] = {0}, limits[$rank];
    unsigned char seen[$rank] = {0};
    size_t offset = 0;
    int empty = 0, i;
    for (i = 0; i < axis_count; ++i) {
        int64_t axis = axes == NULL ? i : axes[i];
        if (axis < 0) {
            axis += $rank;
        }
        if (axis < 0 || axis >= $rank || seen[axis]) {
            return 1;
        }
        seen[axis] = 1;
        const int64_t size = (int64_t)input_shape[axis];
        const int64_t target = (int64_t)shape[axis];
        const int64_t begin = pads[i], end = pads[i + axis_count];
        /* Bound begin before subtracting it, even for extreme int64 inputs. */
        if (begin < -size || begin > target || end != target - size - begin) {
            return 1;
        }
        const int64_t skip = begin < 0 ? -begin : 0;
        limits[axis] = (size_t)(size - skip + (end < 0 ? end : 0));
        begins[axis] = begin > 0 ? (size_t)begin : 0;
        offset += (size_t)skip * strides[axis];
    }
    for (i = 0; i < $rank; ++i) {
        if (!seen[i]) {
            if (input_shape[i] != shape[i]) {
                return 1;
            }
            limits[i] = input_shape[i];
        }
        if (!limits[i]) {
            empty = 1;
        }
    }
    if (count) {
        if (empty && $mapped) {
            return 1;
        }
        $kernel(out, empty ? in : in + offset, ${fill_argument}count,
            $rank, shape, limits, begins, strides);
    }
    return 0;
}""")


def _pad(context: NodeContext, *, attribute: str | None) -> NodeEmission:
    if context.since_version == 1:
        verify_spatial_schema(context)
    source = context.require_input(0)
    result = context.require_output(0)
    fill = context.optional_input(2)
    if source.elem_type != result.elem_type or (
        fill is not None and fill.elem_type != source.elem_type
    ):
        raise CompileError(
            f"Node `{context.label}`: Pad requires matching element types."
        )
    if source.elem_type == TensorProto.BFLOAT16 and context.since_version < 13:
        raise CompileError(
            f"Node `{context.label}`: bfloat16 requires Pad-13 or newer."
        )
    mode = _mode(context)
    element = c_type(result.elem_type)
    name = kernel_name(context, mode, element)
    definition = (
        _CONSTANT_TEMPLATE.substitute(name=name, element=element)
        if mode == "constant"
        else _MAPPED_TEMPLATE.substitute(
            name=name, element=element, mapping=_MAPPINGS[mode]
        )
    )
    kernel = CFunction(name, definition)
    if attribute is None and any(
        context.optional_input(i) is not None and context.constant_input(i) is None
        for i in (1, 3)
    ):
        return _runtime_pad(context, mode, kernel)

    begins, ends = _pads(context, attribute, rank=len(source.shape))
    verify_shape(
        context,
        result,
        [size + begin + end for size, begin, end in zip(source.shape, begins, ends)],
    )
    if result.elem_count == 0:
        return NodeEmission(functions=(), statements=())

    limits = [
        size + min(0, begin) + min(0, end)
        for size, begin, end in zip(source.shape, begins, ends)
    ]
    if any(size < 0 for size in limits):
        raise CompileError(f"Node `{context.label}`: Pad crops beyond the input.")
    if mode != "constant":
        _verify_readable(context, limits, result.shape, mode)

    strides = row_major_strides(source.shape)
    offset = sum(max(0, -begin) * stride for begin, stride in zip(begins, strides))
    arguments = [
        result.expr,
        f"{source.expr} + {offset}" if offset and 0 not in limits else source.expr,
        *([_fill(context, attribute)] if mode == "constant" else []),
        f"{result.elem_count}u",
        str(len(result.shape)),
        extents(result.shape),
        extents(limits),
        extents([max(0, begin) for begin in begins]),
        extents(strides),
    ]
    return NodeEmission(
        functions=(kernel,),
        statements=(call_kernel(name, arguments),),
    )


def _runtime_pad(context: NodeContext, mode: str, kernel: CFunction) -> NodeEmission:
    source = context.require_input(0)
    result = context.require_output(0)
    pads = context.require_input(1)
    axes = context.optional_input(3)
    rank = len(source.shape)
    count = rank if axes is None else axes.elem_count
    if not rank or rank != len(result.shape) or count > rank:
        raise CompileError(
            f"Node `{context.label}`: Pad axes and result must match the input rank."
        )
    if pads.elem_type != TensorProto.INT64 or pads.shape != (count * 2,):
        raise CompileError(
            f"Node `{context.label}`: Pad requires two int64 pads per axis."
        )
    if axes is not None and (
        len(axes.shape) != 1
        or axes.elem_type not in (TensorProto.INT32, TensorProto.INT64)
    ):
        raise CompileError(
            f"Node `{context.label}`: Pad axes must be an int32 or int64 vector."
        )

    fixed_axes = context.constant_input(3)
    changed = {axis for axis in range(rank) if source.shape[axis] != result.shape[axis]}
    if len(changed) > count or (
        fixed_axes is not None
        and not changed.issubset(normalize_axes(context, fixed_axes.tolist(), rank))
    ):
        raise CompileError(
            f"Node `{context.label}`: Pad axes cannot produce the declared shape."
        )

    constant = mode == "constant"
    element = c_type(result.elem_type)
    index = c_type(axes.elem_type) if axes is not None else "int64_t"
    name = f"{kernel.name}_runtime_{index}_{rank}"
    definition = _RUNTIME_PAD.substitute(
        name=name,
        element=element,
        index=index,
        rank=rank,
        kernel=kernel.name,
        mapped=int(not constant),
        fill_parameter=f"{element} value, " if constant else "",
        fill_argument="value, " if constant else "",
    )
    arguments = [
        result.expr,
        source.expr,
        *([_fill(context, None)] if constant else []),
        pads.expr,
        axes.expr if axes is not None else "NULL",
        str(count),
        f"{result.elem_count}u",
        extents(result.shape),
        extents(source.shape),
        extents(row_major_strides(source.shape)),
    ]
    return NodeEmission(
        functions=(kernel, CFunction(name, definition)),
        statements=(checked_call(context, name, arguments),),
    )


def _mode(context: NodeContext) -> str:
    value = context.attribute("mode", b"constant")
    mode = value.decode() if isinstance(value, bytes) else str(value)
    if mode == "wrap" and context.since_version < 19:
        raise CompileError(f"Node `{context.label}`: wrap requires Pad-19 or newer.")
    if mode == "constant" or mode in _MAPPINGS:
        return mode
    raise CompileError(
        f"Node `{context.label}`: `Pad` mode `{mode}` is not one of the modes ONNX "
        f"defines ({', '.join(['constant', *sorted(_MAPPINGS)])})."
    )


def _pads(
    context: NodeContext, attribute: str | None, *, rank: int
) -> tuple[list[int], list[int]]:
    """The pad before and after each axis, zero for the axes the node leaves out."""
    values = _pad_values(context, attribute)
    if context.since_version == 1 and any(p < 0 for p in values):
        raise CompileError(f"Node `{context.label}`: cropping requires Pad-2 or newer.")
    axes = _axes(context, rank)
    if len(values) != 2 * len(axes):
        raise CompileError(
            f"Node `{context.label}`: `Pad` was given {len(values)} pad(s) for "
            f"{len(axes)} axis/axes; ONNX defines two — a begin and an end — per axis."
        )
    begins = [0] * rank
    ends = [0] * rank
    seen: set[int] = set()
    for position, axis in enumerate(axes):
        if axis in seen:
            raise CompileError(
                f"Node `{context.label}`: `Pad` names axis {axis} of its operand more "
                "than once."
            )
        seen.add(axis)
        begins[axis] = values[position]
        ends[axis] = values[len(axes) + position]
    return begins, ends


def _pad_values(context: NodeContext, attribute: str | None) -> list[int]:
    if attribute is not None:
        declared = context.attribute(attribute, None)
        if declared is None:
            raise CompileError(
                f"Node `{context.label}`: `Pad` requires the `{attribute}` attribute at "
                f"opset version {context.since_version}."
            )
        return [int(value) for value in declared]
    return _constant_operand(context, 1, "pads")


def _axes(context: NodeContext, rank: int) -> list[int]:
    """Which axes the pads apply to: the ones the node names, or every one of them."""
    if context.optional_input(3) is None:
        return list(range(rank))
    return [
        normalize_axis(context, axis, rank)
        for axis in _constant_operand(context, 3, "axes")
    ]


def _fill(context: NodeContext, attribute: str | None) -> str:
    """What a constant pad is filled with, as a C expression.

    From 11 on it is an operand rather than an attribute, and one whose value decides
    nothing about any shape — so it is read at run time and needs no folding.
    """
    result = context.require_output(0)
    if attribute is not None:
        value = context.float_attribute("value")
        if result.elem_type == TensorProto.FLOAT16:
            return f"{np.float16(value).view(np.uint16).item()}u"
        return scalar_literal(value, result.elem_type)
    operand = context.optional_input(2)
    if operand is None:
        return scalar_literal(0, result.elem_type)
    if operand.elem_count != 1:
        raise CompileError(
            f"Node `{context.label}`: `Pad` fills with `{operand.name}`, which holds "
            f"{operand.elem_count} values; ONNX defines it as a single one."
        )
    return f"{operand.expr}[0]"


def _constant_operand(context: NodeContext, index: int, role: str) -> list[int]:
    operand = context.require_input(index)
    values = context.constant_input(index)
    if values is None:
        raise CompileError(
            f"Node `{context.label}`: `Pad` takes its {role} from `{operand.name}`, which "
            "is not known at compile time; where the operand sits inside the result — and "
            "the shape of the result itself — then depends on input data, which the C "
            "compiler cannot compile."
        )
    return [int(value) for value in values.reshape(-1)]


def _verify_readable(
    context: NodeContext, source: Sequence[int], result: Sequence[int], mode: str
) -> None:
    """Refuse a mode that would have to read a value from an axis that holds none.

    Every mode but `constant` fills the result out of the operand, so an axis the operand is
    empty along has nothing to fill a wider result with — as ONNX's own reference refuses too.
    """
    for axis, (extent, wanted) in enumerate(zip(source, result)):
        if extent == 0 and wanted > 0:
            raise CompileError(
                f"Node `{context.label}`: `Pad` in mode `{mode}` fills axis {axis} of its "
                f"result, which measures {wanted}, from an operand that is empty along it."
            )


register_kernel("", "Pad", (1,), partial(_pad, attribute="paddings"))
register_kernel("", "Pad", _ATTRIBUTE_VERSIONS, partial(_pad, attribute="pads"))
register_kernel("", "Pad", _OPERAND_VERSIONS, partial(_pad, attribute=None))
