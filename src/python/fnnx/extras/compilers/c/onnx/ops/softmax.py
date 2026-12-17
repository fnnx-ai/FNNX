"""Softmax, LogSoftmax and Hardmax: the normalizations that run along one axis.

Before opset 13 each row covers all dimensions from the named axis onward.
"""

from __future__ import annotations

from functools import partial
from string import Template

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import HALF_TYPES, c_type, numpy_dtype_name
from fnnx.extras.compilers.c.onnx.emit import scalar_literal
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.axes import (
    GROUP_PARAMETERS,
    call_kernel,
    group_axes,
    kernel_name,
    normalize_axis,
    offset_helper,
    verify_same_shape,
)
from fnnx.extras.compilers.c.onnx.ops.broadcast import combiner, expand
from fnnx.extras.compilers.c.onnx.ops.low_precision import Conversions
from fnnx.extras.compilers.c.onnx.ops.reduce import extremum_test

_VERSIONS = (1, 11, 13)

# The group's largest element is subtracted from every exponent, so nothing overflows and
# the result is unchanged; the reference evaluator normalizes the same way, and LogSoftmax
# is the logarithm of what Softmax computes rather than a formula of its own — which is what
# ONNX defines it as, down to where the underflow to zero puts an infinity.
_SOFTMAX_TEMPLATE = Template("""\
static void $name(
    $element* out,
    const $element* in,
$parameters)
{
    size_t group, index;
    for (group = 0; group < group_count; ++group) {
        const size_t base = $offset(group, kept_rank, kept_shape, kept_strides);
        $accumulator largest = -INFINITY;
        $accumulator total = $zero;
        for (index = 0; index < group_size; ++index) {
            const size_t position = base
                + $offset(index, reduced_rank, reduced_shape, reduced_strides);
            largest = $maximum(largest, $value);
        }
        for (index = 0; index < group_size; ++index) {
            const size_t position = base
                + $offset(index, reduced_rank, reduced_shape, reduced_strides);
            total += $weight;
        }
$round_total        for (index = 0; index < group_size; ++index) {
            const size_t position = base
                + $offset(index, reduced_rank, reduced_shape, reduced_strides);
            out[position] = $result;
        }
    }
}""")

_HARDMAX_TEMPLATE = Template("""\
static void $name(
    $element* out,
    const $element* in,
$parameters)
{
    size_t group, index;
    for (group = 0; group < group_count; ++group) {
        const size_t base = $offset(group, kept_rank, kept_shape, kept_strides);
        $element best = $zero;
        int64_t chosen = 0;
        for (index = 0; index < group_size; ++index) {
            const $element x = in[base
                + $offset(index, reduced_rank, reduced_shape, reduced_strides)];
            if (index == 0 || ($better)) {
                best = x;
                chosen = (int64_t)index;
            }
        }
        for (index = 0; index < group_size; ++index) {
            out[base + $offset(index, reduced_rank, reduced_shape, reduced_strides)] =
                (index == (size_t)chosen) ? $one : $zero;
        }
    }
}""")


def _softmax(context: NodeContext, *, logarithmic: bool) -> NodeEmission:
    elem_type = context.require_output(0).elem_type
    if context.require_input(0).elem_type != elem_type:
        raise CompileError(
            f"Node `{context.label}`: `{context.node.op_type}` requires matching tensor types."
        )
    accumulator = TensorProto.FLOAT if elem_type in HALF_TYPES else elem_type
    largest = combiner(context, accumulator, largest=True)
    offset = offset_helper(context.prefix)
    conversions = Conversions(context.prefix)
    name = kernel_name(context, numpy_dtype_name(elem_type))
    value = conversions.operand(elem_type, "in[position]")
    weight = expand(f"exp$f({value} - largest)", accumulator)
    round_total = ""
    if elem_type == TensorProto.FLOAT16:
        # Match the FP16 subtraction and exponential, with a float sum
        # rounded once before division, as in ONNX's reference Softmax.
        shift = conversions.rounded(elem_type, f"{value} - largest")
        weight = conversions.rounded(elem_type, f"exp({shift})")
        denominator = conversions.rounded(elem_type, "total")
        # A large flat row can have a finite sum outside the FP16 range.
        round_total = f"        if (total <= 65504.0f) total = (float){denominator};\n"
    normalized = f"{weight} / total"
    result = f"log$f({normalized})" if logarithmic else normalized
    if logarithmic and context.since_version < 13:
        result = f"({value} - largest) - log$f(total)"
    result = expand(result, accumulator)
    definition = _SOFTMAX_TEMPLATE.substitute(
        name=name,
        element=c_type(elem_type),
        accumulator=c_type(accumulator),
        parameters=GROUP_PARAMETERS,
        offset=offset.name,
        maximum=largest.name,
        value=value,
        zero=scalar_literal(0, accumulator),
        weight=weight,
        round_total=round_total,
        result=conversions.write(elem_type, result)
        if elem_type in HALF_TYPES
        else result,
    )
    return _emit(
        context, CFunction(name, definition), (offset, largest, *conversions.helpers)
    )


def _hardmax(context: NodeContext) -> NodeEmission:
    """One where the group's largest element is, zero everywhere else, ties going first."""
    elem_type = context.require_output(0).elem_type
    offset = offset_helper(context.prefix)
    name = kernel_name(context, numpy_dtype_name(elem_type))
    definition = _HARDMAX_TEMPLATE.substitute(
        name=name,
        element=c_type(elem_type),
        parameters=GROUP_PARAMETERS,
        offset=offset.name,
        zero=scalar_literal(0, elem_type),
        one=scalar_literal(1, elem_type),
        better=extremum_test(elem_type, largest=True, last=False),
    )
    return _emit(context, CFunction(name, definition), (offset,))


def _emit(
    context: NodeContext, kernel: CFunction, helpers: tuple[CFunction, ...]
) -> NodeEmission:
    source = context.require_input(0)
    result = context.require_output(0)
    verify_same_shape(context, source, result)
    axis = normalize_axis(context, context.int_attribute("axis"), len(source.shape))
    axes = (
        (axis,)
        if context.since_version >= 13
        else tuple(range(axis, len(source.shape)))
    )
    grouping = group_axes(source.shape, axes)
    return NodeEmission(
        functions=(*helpers, kernel),
        statements=(
            call_kernel(kernel.name, [result.expr, source.expr, *grouping.arguments]),
        ),
    )


register_kernel("", "Softmax", _VERSIONS, partial(_softmax, logarithmic=False))
register_kernel("", "LogSoftmax", _VERSIONS, partial(_softmax, logarithmic=True))
register_kernel("", "Hardmax", _VERSIONS, _hardmax)
