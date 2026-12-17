"""Unique via an indirect stable mergesort, using two static vectors of slice indices."""

from __future__ import annotations

import math
from string import Template

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.bounds import selection_shape
from fnnx.extras.compilers.c.onnx.dtypes import (
    FLOAT_TYPES,
    HALF_TYPES,
    c_type,
    numpy_dtype_name,
)
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    ScratchBuffer,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.axes import checked_call, kernel_name
from fnnx.extras.compilers.c.onnx.ops.low_precision import Conversions

_COMPARE = Template("""\
static int $name(const $element* x, size_t outer, size_t width, size_t inner,
                 size_t left, size_t right, int slices)
{
    size_t i, j;
    int has_nan = 0;
    for (i = 0; i < outer; ++i) {
        for (j = 0; j < inner; ++j) {
            const $compute a = $left;
            const $compute b = $right;
            $nan
            if (a < b) return -1;
            if (a > b) return 1;
        }
    }
    /* NaNs coalesce in a flattened vector, but slices with NaNs remain distinct. */
    return has_nan && slices ? (left > right) - (left < right) : 0;
}""")


_UNIQUE = Template("""\
static int $name($element* y, int64_t* indices, int64_t* inverse, int64_t* counts,
                 const $element* x, size_t outer, size_t width, size_t inner,
                 int sorted, int slices, size_t capacity, int exact,
                 size_t* y_len, size_t* indices_len, size_t* counts_len,
                 int64_t* order, int64_t* groups)
{
    size_t i, j, k, step, count = 0, next = 0;
    for (i = 0; i < width; ++i) order[i] = (int64_t)i;
    for (step = 1; step < width; step *= 2) {
        for (i = 0; i < width; i += step * 2) {
            const size_t middle = i + step < width ? i + step : width;
            const size_t end = middle + step < width ? middle + step : width;
            size_t left = i, right = middle;
            for (j = i; j < end; ++j) {
                if (right == end || (left < middle &&
                    $compare(x, outer, width, inner, order[left], order[right], slices) <= 0)) {
                    groups[j] = order[left++];
                } else {
                    groups[j] = order[right++];
                }
            }
        }
        int64_t* swap = order;
        order = groups;
        groups = swap;
    }
    for (i = 0; i < width; ++i) {
        if (i == 0 || $compare(x, outer, width, inner, order[i-1], order[i], slices) != 0) ++count;
        groups[order[i]] = (int64_t)(count - 1);
    }
    if (count > capacity || (exact && count != capacity)) return 1;
    if (y_len) *y_len = count;
    if (indices_len) *indices_len = count;
    if (counts_len) *counts_len = count;

    /* Reuse the sorted permutation to map each group into output order. */
    for (i = 0; i < count; ++i) order[i] = -1;
    for (i = 0; i < width; ++i) {
        const size_t group = (size_t)groups[i];
        if (order[group] < 0) {
            const size_t target = sorted ? group : next++;
            order[group] = (int64_t)target;
            if (indices) indices[target] = (int64_t)i;
            if (counts) counts[target] = 0;
            for (j = 0; j < outer; ++j) {
                for (k = 0; k < inner; ++k) {
                    y[(j * count + target) * inner + k] = x[(j * width + i) * inner + k];
                }
            }
        }
        if (inverse) inverse[i] = order[group];
        if (counts) ++counts[order[group]];
    }
    return 0;
}""")


def _unique(context: NodeContext) -> NodeEmission:
    source = context.require_input(0)
    context.require_output(0)
    shape, axis = selection_shape(context.node, source.shape)
    width = shape[axis]
    sorted_flag = context.int_attribute("sorted")
    if sorted_flag not in (0, 1):
        raise CompileError(f"Node `{context.label}`: Unique requires sorted=0 or 1.")
    outputs = [*context.outputs] + [None] * (4 - len(context.outputs))
    fixed = {
        output.shape[axis if index == 0 else 0]
        for index, output in enumerate(outputs)
        if output is not None and index != 2 and output.length_expr is None
    }
    if len(fixed) > 1:
        raise CompileError(
            f"Node `{context.label}`: conflicting Unique output lengths."
        )
    name = kernel_name(context, numpy_dtype_name(source.elem_type))
    compare = f"{name}_compare"
    order, groups = f"{name}_order", f"{name}_groups"
    args = [output.expr if output else "NULL" for output in outputs]
    args.extend(
        [
            source.expr,
            str(math.prod(shape[:axis])),
            str(width),
            str(math.prod(shape[axis + 1 :])),
            str(sorted_flag),
            str(int(context.attribute("axis", None) is not None)),
            str(next(iter(fixed), width)),
            str(int(bool(fixed))),
        ]
    )
    args.extend(
        (output.length_expr if output else None) or "NULL"
        for output in (outputs[0], outputs[1], outputs[3])
    )
    args.extend([order, groups])
    nan = ""
    if source.elem_type in FLOAT_TYPES | HALF_TYPES:
        nan = """if (!!isnan(a) != !!isnan(b)) return isnan(a) ? 1 : -1;
            if (isnan(a)) has_nan = 1;"""
    element = c_type(source.elem_type)
    conversions = Conversions(context.prefix)
    comparator = _COMPARE.substitute(
        name=compare,
        element=element,
        compute="float" if source.elem_type in HALF_TYPES else element,
        left=conversions.operand(source.elem_type, "x[(i * width + left) * inner + j]"),
        right=conversions.operand(
            source.elem_type, "x[(i * width + right) * inner + j]"
        ),
        nan=nan,
    )
    return NodeEmission(
        functions=(
            *conversions.helpers,
            CFunction(compare, comparator),
            CFunction(
                name, _UNIQUE.substitute(name=name, element=element, compare=compare)
            ),
        ),
        statements=(checked_call(context, name, args),),
        scratch=tuple(
            ScratchBuffer(symbol, TensorProto.INT64, width)
            for symbol in (order, groups)
        ),
    )


register_kernel("", "Unique", (11, 28), _unique)
