"""Checked ONNX Slice operands for a fixed-size output."""

from __future__ import annotations

from string import Template

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import c_type
from fnnx.extras.compilers.c.onnx.kernels import CFunction, NodeContext, NodeEmission
from fnnx.extras.compilers.c.onnx.ops.axes import (
    checked_call,
    kernel_name,
    normalize_axes,
)
from fnnx.extras.compilers.c.onnx.ops.broadcast import extents


_RUNTIME_SLICE = Template("""\
static int $name(
    $element* out,
    const $element* in,
    const $index* starts,
    const $index* ends,
    const $index* axes,
    const $index* steps,
    int axis_count,
    const size_t* shape,
    const size_t* result,
    size_t count)
{
    int64_t first[$rank] = {0}, stride[$rank] = {0};
    int i;
    size_t index;
    for (i = 0; i < axis_count; ++i) {
        int64_t axis = axes == NULL ? i : axes[i];
        const int64_t step = steps == NULL ? 1 : steps[i];
        if (axis < 0) {
            axis += $rank;
        }
        if (axis < 0 || axis >= $rank || stride[axis] != 0 || step == 0) {
            return 1;
        }
        const int64_t size = (int64_t)shape[axis];
        const int64_t upper = size - (step < 0);
        const int64_t lower = step < 0 ? -1 : 0;
        int64_t start = starts[i] < 0 ? starts[i] + size : starts[i];
        int64_t end = ends[i] < 0 ? ends[i] + size : ends[i];
        if (start < 0) {
            start = 0;
        }
        start = start > upper ? upper : start;
        end = end < lower ? lower : (end > upper ? upper : end);

        /* The signed magnitude of INT64_MIN is unrepresentable. */
        const uint64_t step_size = step < 0 ? 0 - (uint64_t)step : (uint64_t)step;
        const int64_t span = step < 0 ? start - end : end - start;
        const uint64_t length = span > 0 ? 1 + (uint64_t)(span - 1) / step_size : 0;
        if (length != result[axis]) {
            return 1;
        }
        first[axis] = start;
        stride[axis] = step;
    }
    for (i = 0; i < $rank; ++i) {
        if (stride[i] == 0) {
            if (shape[i] != result[i]) {
                return 1;
            }
            stride[i] = 1;
        }
    }

    for (index = 0; index < count; ++index) {
        size_t remaining = index, source = 0, factor = 1;
        for (i = $rank - 1; i >= 0; --i) {
            const int64_t coordinate = (int64_t)(remaining % result[i]);
            source += (size_t)(first[i] + coordinate * stride[i]) * factor;
            remaining /= result[i];
            factor *= shape[i];
        }
        out[index] = in[source];
    }
    return 0;
}""")


def runtime_slice(context: NodeContext) -> NodeEmission:
    source = context.require_input(0)
    result = context.require_output(0)
    starts = context.require_input(1)
    ends = context.require_input(2)
    axes = context.optional_input(3)
    steps = context.optional_input(4)
    rank = len(source.shape)
    if (
        not rank
        or rank != len(result.shape)
        or any(out > size for out, size in zip(result.shape, source.shape, strict=True))
    ):
        raise CompileError(
            f"Node `{context.label}`: Slice cannot produce shape {list(result.shape)} "
            f"from {list(source.shape)}."
        )

    if starts.elem_type not in (TensorProto.INT32, TensorProto.INT64) or any(
        operand is not None
        and (
            operand.elem_type != starts.elem_type
            or operand.shape != (starts.elem_count,)
        )
        for operand in (starts, ends, axes, steps)
    ):
        raise CompileError(
            f"Node `{context.label}`: Slice indices must be int32 or int64 vectors "
            "of the same type and length."
        )
    if starts.elem_count > rank:
        raise CompileError(
            f"Node `{context.label}`: Slice names more axes than its input rank."
        )
    fixed_axes = context.constant_input(3)
    if fixed_axes is not None:
        normalize_axes(context, fixed_axes.tolist(), rank)
    fixed_steps = context.constant_input(4)
    if fixed_steps is not None and 0 in fixed_steps:
        raise CompileError(f"Node `{context.label}`: Slice steps by 0.")

    element = c_type(result.elem_type)
    index = c_type(starts.elem_type)
    name = kernel_name(context, element, index, str(rank))
    definition = _RUNTIME_SLICE.substitute(
        name=name, element=element, index=index, rank=rank
    )
    arguments = [
        result.expr,
        source.expr,
        starts.expr,
        ends.expr,
        axes.expr if axes is not None else "NULL",
        steps.expr if steps is not None else "NULL",
        str(starts.elem_count),
        extents(source.shape),
        extents(result.shape),
        f"{result.elem_count}u",
    ]
    return NodeEmission(
        functions=(CFunction(name, definition),),
        statements=(checked_call(context, name, arguments),),
    )
