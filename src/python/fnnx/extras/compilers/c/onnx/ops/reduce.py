"""The reductions: the Reduce* family over any set of axes, and ArgMax/ArgMin.

Every one of them folds the elements of a group into a single value, so they share one loop
nest — the group loop and the element loop the named axes describe — and differ only in what
the fold starts from, what it does per element, and what it makes of the accumulator. ONNX
moved `axes` from an attribute to an input partway through the family's history; both
conventions reach the same emitter once the axes are resolved.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from string import Template

import numpy as np
from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import (
    BINARY_FORMATS,
    FLOAT_TYPES,
    HALF_TYPES,
    UNSIGNED_TYPES,
    c_type,
    element_bits,
    numpy_dtype_name,
)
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
    checked_call,
    group_axes,
    kernel_name,
    normalize_axes,
    normalize_axis,
    offset_helper,
    verify_group_count,
    verify_shape,
)
from fnnx.extras.compilers.c.onnx.ops.broadcast import (
    combiner,
    expand,
    extents,
    math_suffix,
)
from fnnx.extras.compilers.c.onnx.ops.casts import integer_result
from fnnx.extras.compilers.c.onnx.ops.low_precision import Conversions

# The revisions that take `axes` as an attribute, and the ones that take it as an input.
# ReduceSum moved at 13 and the rest of the family at 18; the revisions listed alongside each
# move only widened type constraints — 12 added the int8 families to ReduceMax/ReduceMin and
# 20 the boolean ones — which leaves the emitted code unchanged.
_ATTRIBUTE_VERSIONS = (1, 11, 13)
_INPUT_VERSIONS = (18,)
_LOG_INPUT_VERSIONS = (18, 28)
_SUM_ATTRIBUTE_VERSIONS = (1, 11)
_SUM_INPUT_VERSIONS = (13,)
_EXTREMUM_ATTRIBUTE_VERSIONS = (1, 11, 12, 13)
_EXTREMUM_INPUT_VERSIONS = (18, 20)

# ArgMax/ArgMin-12 added `select_last_index`, whose default is what the earlier revisions
# compute; 11 allowed a negative axis and 13 widened the type constraints.
_ARG_VERSIONS = (1, 11, 12, 13)

_REDUCE_TEMPLATE = Template("""\
static $returns $name(
    $element* out,
    const $element* in,
$parameters)
{
    size_t group, index;
    for (group = 0; group < group_count; ++group) {
        const size_t base = $offset(group, kept_rank, kept_shape, kept_strides);
        $element total = $identity;
        for (index = 0; index < group_size; ++index) {
            const $element x = in[base
                + $offset(index, reduced_rank, reduced_shape, reduced_strides)];
            total = ($element)($combine);
        }
$check        out[group] = $result;
    }$finish
}""")

# LogSumExp is the one reduction that reads its group twice: the largest element is
# subtracted from every exponent so that no term overflows, and added back afterwards, which
# is how the reference evaluator computes it too.
_LOG_SUM_EXP_TEMPLATE = Template("""\
static $returns $name(
    $element* out,
    const $element* in,
$parameters)
{
    size_t group, index;
    for (group = 0; group < group_count; ++group) {
        const size_t base = $offset(group, kept_rank, kept_shape, kept_strides);
        $element largest = $identity;
        $accumulator total = $accumulator_zero;
        for (index = 0; index < group_size; ++index) {
            largest = ($element)$maximum(largest, in[base
                + $offset(index, reduced_rank, reduced_shape, reduced_strides)]);
        }
$infinite_limit
        for (index = 0; index < group_size; ++index) {
            const $element x = in[base
                + $offset(index, reduced_rank, reduced_shape, reduced_strides)];
            total += exp$suffix($difference);
        }
$store
    }$finish
}""")

_RUNTIME_AXES_TEMPLATE = Template("""\
static int $name(
    $element* out,
    const $element* in,
    const int64_t* axes,
    int count,
    int keepdims,
    const size_t* shape,
    const size_t* output_shape)
{
    unsigned char selected[$rank] = {0};
    size_t sizes[$rank], strides[$rank];
    size_t stride = 1, groups = 1, group_size = 1;
    const int kept_rank = $rank - count;
    int kept = kept_rank, reduced = $rank, i;
    for (i = 0; i < count; ++i) {
        const int64_t axis = axes[i] < 0 ? axes[i] + $rank : axes[i];
        if (axis < 0 || axis >= $rank || selected[axis]) {
            return 1;
        }
        selected[axis] = 1;
    }

    /* Split dimensions into kept and reduced groups, both in memory order. */
    for (i = $rank - 1; i >= 0; --i) {
        const int pos = selected[i] ? --reduced : --kept;
        if (selected[i]) {
            if (keepdims && output_shape[i] != 1) {
                return 1;
            }
            group_size *= shape[i];
        } else {
            if (output_shape[keepdims ? i : pos] != shape[i]) {
                return 1;
            }
            groups *= shape[i];
        }
        sizes[pos] = shape[i];
        strides[pos] = stride;
        stride *= shape[i];
    }
    $prefix$kernel(out, in, groups, group_size, kept_rank, sizes, strides,
        count, sizes + kept_rank, strides + kept_rank);$finish
}""")

_ARG_TEMPLATE = Template("""\
static void $name(
    int64_t* out,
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
        out[group] = chosen;
    }
}""")


@dataclass(frozen=True)
class Fold:
    """How one reduction folds a group, as C over `total`, `x` and `group_size`.

    `identity` is where the fold starts, which is also what a group with no elements at all
    yields — the value the reference evaluator fills such a reduction with. All three
    expressions are `$`-templated over the element type.
    """

    identity: str
    combine: str
    result: str = "total"
    helpers: tuple[CFunction, ...] = ()


# What a kernel builder hands back: the kernel to call, and the functions it calls in turn.
Kernel = tuple[CFunction, tuple[CFunction, ...]]
KernelBuilder = Callable[[NodeContext], Kernel]
Recipe = Callable[[NodeContext], Fold]


def arithmetic_fold(
    context: NodeContext,
    *,
    product: bool = False,
    term: str = "x",
    result: str = "total",
) -> Fold:
    identity, operator = ("$one", "*") if product else ("$zero", "+")
    if context.require_output(0).elem_type in FLOAT_TYPES:
        return Fold(identity, f"total {operator} {term}", result)
    helpers: list[CFunction] = []
    combine = integer_result(
        context, f"(uintmax_t)total {operator} (uintmax_t){term}", helpers
    )
    return Fold(identity, combine, result, tuple(helpers))


def _mean_fold(context: NodeContext) -> Fold:
    """The sum over the group's size, taken in the element type for the float families.

    numpy divides an integer sum in double and casts back, truncating toward zero; a group
    with no elements makes that a 0/0 whose cast numpy leaves undefined, so the integer form
    yields zero there rather than emitting a conversion C does not define either.
    """
    if context.require_output(0).elem_type in FLOAT_TYPES:
        return arithmetic_fold(context, result="total / ($element)group_size")
    # Converting INT64_MAX or UINT64_MAX through double would round out of range.
    return arithmetic_fold(
        context,
        result="group_size <= 1u ? total : ($element)((double)total / (double)group_size)",
    )


def _absolute_sum_fold(context: NodeContext) -> Fold:
    return arithmetic_fold(context, term=_absolute(context))


def _square_sum_fold(context: NodeContext) -> Fold:
    return arithmetic_fold(context, term="x * x")


def _euclidean_fold(context: NodeContext) -> Fold:
    return arithmetic_fold(context, term="x * x", result=_libm(context, "sqrt"))


def _log_sum_fold(context: NodeContext) -> Fold:
    return arithmetic_fold(context, result=_libm(context, "log"))


def _extremum_fold(context: NodeContext, *, largest: bool) -> Fold:
    elem_type = context.require_output(0).elem_type
    if elem_type != context.require_input(0).elem_type:
        raise CompileError(
            f"Node `{context.label}`: extremum requires matching element types."
        )
    if elem_type == TensorProto.BFLOAT16 and context.since_version < 13:
        raise CompileError(
            f"Node `{context.label}`: bfloat16 extrema require opset 13 or newer."
        )
    if elem_type in HALF_TYPES:
        conversions = Conversions(context.prefix)
        left = conversions.read(elem_type, "total")
        right = conversions.read(elem_type, "x")
        comparison = ">" if largest else "<"
        # Both 16-bit formats encode infinity just above the largest finite magnitude.
        fmt = BINARY_FORMATS[elem_type]
        identity = (fmt.largest + 1) | ((1 << (fmt.bits - 1)) if largest else 0)
        return Fold(
            identity=f"{identity}u",
            combine=f"({left} {comparison} {right} || isnan({left})) ? total : x",
            helpers=tuple(conversions.helpers),
        )
    helper = combiner(context, elem_type, largest=largest)
    return Fold(
        identity=extremum_identity(elem_type, largest=largest),
        combine=f"{helper.name}(total, x)",
        helpers=(helper,),
    )


def _absolute(context: NodeContext) -> str:
    """`|x|`, which the integer families take off a comparison rather than from libm."""
    elem_type = context.require_output(0).elem_type
    if elem_type in FLOAT_TYPES:
        return "fabs$f(x)"
    if elem_type in UNSIGNED_TYPES:
        return "x"
    return "((x < $zero) ? 0u - (uintmax_t)x : (uintmax_t)x)"


def _checked_math(context: NodeContext) -> bool:
    return (
        context.node.op_type in {"ReduceL2", "ReduceLogSum", "ReduceLogSumExp"}
        and context.require_output(0).elem_type not in FLOAT_TYPES
    )


def _libm(context: NodeContext, function: str) -> str:
    elem_type = context.require_output(0).elem_type
    if elem_type in FLOAT_TYPES:
        return f"{function}{math_suffix(elem_type)}(total)"
    # The ReduceL2-18 function casts the sum of squares to FLOAT before Sqrt.
    if function == "sqrt" and context.since_version >= 18:
        return "($element)sqrtf((float)total)"
    return f"($element){function}((double)total)"


def extremum_identity(elem_type: int, *, largest: bool) -> str:
    """The neutral element of a max or min fold at this element type.

    Shared with the poolings, whose window is a max fold over part of a tensor.
    """
    if elem_type in FLOAT_TYPES:
        return "-INFINITY" if largest else "INFINITY"
    if elem_type == TensorProto.BOOL:
        return "0" if largest else "1"
    info = np.iinfo(numpy_dtype_name(elem_type))
    return scalar_literal(info.min if largest else info.max, elem_type)


def _fold_kernel(context: NodeContext, *, recipe: Recipe) -> Kernel:
    result = context.require_output(0)
    fold = recipe(context)
    offset = offset_helper(context.prefix)
    name = kernel_name(context, numpy_dtype_name(result.elem_type))
    checked = _checked_math(context)
    check = ""
    if checked:
        # Nonnegative sqrt and positive log both fit the original 32/64-bit
        # type. A negative wrapped sum of squares has no integer square root.
        if context.node.op_type == "ReduceLogSum":
            check = "        if (total <= 0) return 1;\n"
        elif result.elem_type not in UNSIGNED_TYPES:
            check = "        if (total < 0) return 1;\n"
    definition = _REDUCE_TEMPLATE.substitute(
        name=name,
        returns="int" if checked else "void",
        check=check,
        finish="\n    return 0;" if checked else "",
        element=c_type(result.elem_type),
        parameters=GROUP_PARAMETERS,
        offset=offset.name,
        identity=expand(fold.identity, result.elem_type),
        combine=expand(fold.combine, result.elem_type),
        result=expand(fold.result, result.elem_type),
    )
    return CFunction(name, definition), (offset, *fold.helpers)


def _log_sum_exp_kernel(context: NodeContext) -> Kernel:
    elem_type = context.require_output(0).elem_type
    floating = elem_type in FLOAT_TYPES
    accumulator = c_type(elem_type) if floating else "double"
    largest = combiner(context, elem_type, largest=True)
    offset = offset_helper(context.prefix)
    name = kernel_name(context, numpy_dtype_name(elem_type))
    suffix = math_suffix(elem_type) if floating else ""
    difference = f"({accumulator})(x - largest)"
    store = f"        out[group] = ({accumulator})(log{suffix}(total) + ({accumulator})largest);"
    if not floating:
        # The exact gap can span the full unsigned width. Add only the
        # integral correction to largest, preserving even INT64_MAX.
        difference = "-(double)((uintmax_t)largest - (uintmax_t)x)"
        signed = elem_type not in UNSIGNED_TYPES
        maximum = f"{'' if signed else 'U'}INT{element_bits(elem_type)}_MAX"
        adjustment = (
            "        if (largest < -increment && delta > increment) ++increment;\n"
            if signed
            else ""
        )
        store = f"""        if (!group_size) return 1;
        const double delta = log(total);
        if (!(delta >= 0.0 && delta < INT32_MAX)) return 1;
        int32_t increment = (int32_t)delta;
{adjustment}        if (largest > {maximum} - increment) return 1;
        out[group] = largest + increment;"""
    definition = _LOG_SUM_EXP_TEMPLATE.substitute(
        name=name,
        returns="void" if floating else "int",
        finish="" if floating else "\n    return 0;",
        difference=difference,
        store=store,
        element=c_type(elem_type),
        parameters=GROUP_PARAMETERS,
        offset=offset.name,
        identity=extremum_identity(elem_type, largest=True),
        maximum=largest.name,
        accumulator=accumulator,
        accumulator_zero=scalar_literal(
            0, elem_type if floating else TensorProto.DOUBLE
        ),
        suffix=suffix,
        infinite_limit=(
            "        if (isinf(largest)) { out[group] = largest; continue; }"
            if floating
            else ""
        ),
    )
    return CFunction(name, definition), (offset, largest)


def _from_attribute(context: NodeContext, *, build: KernelBuilder) -> NodeEmission:
    """A Reduce* revision whose axes are an attribute; without them it reduces every axis."""
    axes = context.attribute("axes", None)
    return _reduce(context, build, tuple(axes) if axes else None)


def _from_input(context: NodeContext, *, build: KernelBuilder) -> NodeEmission:
    """A Reduce* revision whose axes are an input, which it may also name none through.

    Without axes the op reduces every one of them, or — under `noop_with_empty_axes` — none.
    Reducing none is not the identity: every element becomes a group of its own and still
    goes through the fold, so ReduceL1 over no axes is an absolute value.
    """
    if (
        context.since_version >= 28
        and context.node.op_type in {"ReduceLogSum", "ReduceLogSumExp"}
        and context.require_input(0).elem_type not in FLOAT_TYPES
    ):
        raise CompileError(
            f"Node `{context.label}`: {context.node.op_type}-28 requires floating-point data."
        )
    operand = context.optional_input(1)
    if operand is None or operand.elem_count == 0:
        axes = () if context.int_attribute("noop_with_empty_axes") else None
        return _reduce(context, build, axes)
    values = context.constant_input(1)
    if values is None:
        return _runtime_axes(context, build)
    return _reduce(context, build, tuple(int(axis) for axis in values.reshape(-1)))


def _possible_shape(
    shape: tuple[int, ...], output: tuple[int, ...], count: int, keepdims: bool
) -> bool:
    if keepdims:
        if len(shape) != len(output):
            return False
        changed = 0
        for before, after in zip(shape, output, strict=True):
            if before != after:
                if after != 1:
                    return False
                changed += 1
        return changed <= count <= output.count(1)

    # Deleting axes can only leave a subsequence of the original extents.
    remaining = iter(shape)
    return len(output) == len(shape) - count and all(
        size in remaining for size in output
    )


def _runtime_axes(context: NodeContext, build: KernelBuilder) -> NodeEmission:
    source = context.require_input(0)
    axes = context.require_input(1)
    result = context.require_output(0)
    rank = len(source.shape)
    keepdims = bool(context.int_attribute("keepdims"))
    if len(axes.shape) != 1 or axes.elem_type != TensorProto.INT64:
        raise CompileError(f"Node `{context.label}`: axes must be an int64 vector.")
    if not _possible_shape(source.shape, result.shape, axes.elem_count, keepdims):
        raise CompileError(
            f"Node `{context.label}`: no selection of {axes.elem_count} axes reduces "
            f"{list(source.shape)} to the declared shape {list(result.shape)}."
        )

    kernel, helpers = build(context)
    name = f"{kernel.name}_axes_{rank}"
    checked = _checked_math(context)
    definition = _RUNTIME_AXES_TEMPLATE.substitute(
        name=name,
        element=c_type(result.elem_type),
        rank=rank,
        kernel=kernel.name,
        prefix="return " if checked else "",
        finish="" if checked else "\n    return 0;",
    )
    arguments = [
        result.expr,
        source.expr,
        axes.expr,
        str(axes.elem_count),
        str(int(keepdims)),
        extents(source.shape),
        extents(result.shape),
    ]
    return NodeEmission(
        functions=(*helpers, kernel, CFunction(name, definition)),
        statements=(checked_call(context, name, arguments),),
    )


def _reduce(
    context: NodeContext, build: KernelBuilder, axes: Sequence[int] | None
) -> NodeEmission:
    """Emit the fold over `axes`, where None stands for every axis and `()` for none."""
    source = context.require_input(0)
    result = context.require_output(0)
    rank = len(source.shape)
    selected = (
        tuple(range(rank)) if axes is None else normalize_axes(context, axes, rank)
    )
    grouping = group_axes(source.shape, selected)
    keepdims = context.int_attribute("keepdims")
    expected = tuple(
        1 if axis in selected else size
        for axis, size in enumerate(source.shape)
        if keepdims or axis not in selected
    )
    verify_shape(context, result, expected)

    kernel, helpers = build(context)
    args = [result.expr, source.expr, *grouping.arguments]
    call = (
        checked_call(context, kernel.name, args)
        if _checked_math(context)
        else call_kernel(kernel.name, args)
    )
    return NodeEmission(functions=(*helpers, kernel), statements=(call,))


def _arg_extremum(context: NodeContext, *, largest: bool) -> NodeEmission:
    """ArgMax or ArgMin: the index of a group's extreme element, as numpy chooses it.

    A NaN is the extreme of any group it appears in, and the first one there wins, since
    nothing that follows can better it; `select_last_index` reverses which of several equal
    extremes is reported, exactly as the reference evaluator's own flip does.
    """
    source = context.require_input(0)
    result = context.require_output(0)
    last = bool(context.attribute("select_last_index", 0))
    axis = normalize_axis(context, context.int_attribute("axis"), len(source.shape))
    grouping = group_axes(source.shape, (axis,))
    verify_group_count(context, grouping, result)

    offset = offset_helper(context.prefix)
    name = kernel_name(
        context, "last" if last else "first", numpy_dtype_name(source.elem_type)
    )
    definition = _ARG_TEMPLATE.substitute(
        name=name,
        element=c_type(source.elem_type),
        parameters=GROUP_PARAMETERS,
        offset=offset.name,
        zero=scalar_literal(0, source.elem_type),
        better=extremum_test(source.elem_type, largest=largest, last=last),
    )
    return NodeEmission(
        functions=(offset, CFunction(name, definition)),
        statements=(
            call_kernel(name, [result.expr, source.expr, *grouping.arguments]),
        ),
    )


def extremum_test(elem_type: int, *, largest: bool, last: bool) -> str:
    """Whether `x` replaces `best`, under numpy's NaN-aware ordering.

    Shared with Hardmax, which is an ArgMax that writes a one-hot group rather than an index.
    """
    comparison = (">" if largest else "<") + ("=" if last else "")
    if elem_type not in FLOAT_TYPES:
        return f"x {comparison} best"
    if last:
        # A NaN betters anything, itself included, so the last of them is what is reported.
        return f"isnan(x) || (!isnan(best) && x {comparison} best)"
    return f"!isnan(best) && (isnan(x) || x {comparison} best)"


def _register_reduction(
    op_type: str,
    build: KernelBuilder,
    attribute_versions: tuple[int, ...],
    input_versions: tuple[int, ...],
) -> None:
    """Both axes conventions of one reduction, each at the revisions that take it."""
    register_kernel(
        "", op_type, attribute_versions, partial(_from_attribute, build=build)
    )
    register_kernel("", op_type, input_versions, partial(_from_input, build=build))


# The family: how each op folds a group, and the revisions of both axes conventions.
_REDUCTIONS: tuple[tuple[str, Recipe, tuple[int, ...], tuple[int, ...]], ...] = (
    ("ReduceSum", arithmetic_fold, _SUM_ATTRIBUTE_VERSIONS, _SUM_INPUT_VERSIONS),
    ("ReduceMean", _mean_fold, _ATTRIBUTE_VERSIONS, _INPUT_VERSIONS),
    (
        "ReduceProd",
        partial(arithmetic_fold, product=True),
        _ATTRIBUTE_VERSIONS,
        _INPUT_VERSIONS,
    ),
    ("ReduceL1", _absolute_sum_fold, _ATTRIBUTE_VERSIONS, _INPUT_VERSIONS),
    ("ReduceL2", _euclidean_fold, _ATTRIBUTE_VERSIONS, _INPUT_VERSIONS),
    ("ReduceLogSum", _log_sum_fold, _ATTRIBUTE_VERSIONS, _LOG_INPUT_VERSIONS),
    ("ReduceSumSquare", _square_sum_fold, _ATTRIBUTE_VERSIONS, _INPUT_VERSIONS),
    (
        "ReduceMax",
        partial(_extremum_fold, largest=True),
        _EXTREMUM_ATTRIBUTE_VERSIONS,
        _EXTREMUM_INPUT_VERSIONS,
    ),
    (
        "ReduceMin",
        partial(_extremum_fold, largest=False),
        _EXTREMUM_ATTRIBUTE_VERSIONS,
        _EXTREMUM_INPUT_VERSIONS,
    ),
)

for _op_type, _recipe, _attribute_versions, _input_versions in _REDUCTIONS:
    _register_reduction(
        _op_type,
        partial(_fold_kernel, recipe=_recipe),
        _attribute_versions,
        _input_versions,
    )
_register_reduction(
    "ReduceLogSumExp", _log_sum_exp_kernel, _ATTRIBUTE_VERSIONS, _LOG_INPUT_VERSIONS
)
register_kernel("", "ArgMax", _ARG_VERSIONS, partial(_arg_extremum, largest=True))
register_kernel("", "ArgMin", _ARG_VERSIONS, partial(_arg_extremum, largest=False))
