"""Runtime checks for operators whose output layout is fixed by the model."""

from __future__ import annotations

from collections.abc import Sequence
from string import Template

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import FLOAT_TYPES, HALF_TYPES
from fnnx.extras.compilers.c.onnx.emit import INVALID_ARGUMENT_STATUS
from fnnx.extras.compilers.c.onnx.kernels import CFunction, NodeContext, NodeEmission
from fnnx.extras.compilers.c.onnx.ops.axes import checked_call
from fnnx.extras.compilers.c.onnx.ops.broadcast import extents
from fnnx.extras.compilers.c.onnx.ops.low_precision import Conversions


def reject_if(context: NodeContext, conditions: Sequence[str]) -> tuple[str, ...]:
    if not conditions:
        return ()
    condition = " ||\n    ".join(conditions)
    status = f"{context.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
    return (f"if ({condition}) {{\n    return {status};\n}}",)


def check_values(
    context: NodeContext, expected: Sequence[int], index: int = 1
) -> tuple[str, ...]:
    operand = context.require_input(index)
    if operand.elem_count != len(expected):
        raise CompileError(
            f"Node `{context.label}`: expected {len(expected)} value(s) in "
            f"`{operand.name}`, got {operand.elem_count}."
        )
    return reject_if(
        context, [f"{operand.expr}[{i}] != {value}" for i, value in enumerate(expected)]
    )


def axis_extent(
    context: NodeContext, axis: int, conversions: Conversions | None = None
) -> tuple[int, tuple[str, ...]]:
    """OneHot depth or TopK count at the axis the operand sizes."""
    operand = context.require_input(1)
    output = context.require_output(0)
    if operand.elem_count != 1 or axis >= len(output.shape):
        raise CompileError(
            f"Node `{context.label}`: expected one extent for output axis {axis}."
        )
    fixed = context.constant_input(1)
    if fixed is not None:
        return int(fixed.reshape(-1)[0]), ()
    extent = output.shape[axis]
    value = f"{operand.expr}[0]"
    if conversions is not None:
        value = conversions.read(operand.elem_type, value)
    if operand.elem_type in FLOAT_TYPES | HALF_TYPES:
        # OneHot truncates floating depth before use. Compare in double to
        # reject NaN and infinity without an out-of-range conversion to int.
        value = f"trunc((double){value})"
    return extent, reject_if(context, [f"{value} != {extent}"])


_RESHAPE = Template("""\
static int $name(const int64_t* shape, int allow_zero,
    int in_rank, const size_t* input, int out_rank, const size_t* output)
{
    int i, inferred = 0, explicit_zero = 0;
    for (i = 0; i < out_rank; ++i) {
        int64_t dim = shape[i];
        if (dim == -1) {
            if (inferred) return 1;
            inferred = 1;
            continue;
        }
        if (dim == 0 && !allow_zero) {
            if (i >= in_rank) return 1;
            dim = (int64_t)input[i];
        }
        if (dim < 0 || (uint64_t)dim != output[i]) return 1;
        if (dim == 0) explicit_zero = 1;
    }
    return inferred && explicit_zero;
}""")

# Removing the named singleton axes from the larger shape must reproduce the
# smaller one. Scanning the supplied axes avoids any rank-dependent workspace.
_SINGLETONS = Template("""\
static int $name(const int64_t* axes, int count,
    int rank, const size_t* larger, const size_t* smaller)
{
    int i, j, kept = 0;
    for (i = 0; i < rank; ++i) {
        int found = 0;
        for (j = 0; j < count; ++j) {
            if (axes[j] == i || axes[j] == i - rank) {
                if (found || larger[i] != 1) return 1;
                found = 1;
            }
        }
        if (!found && (kept >= rank - count || larger[i] != smaller[kept++])) return 1;
    }
    return kept != rank - count;
}""")


def relabel_check(context: NodeContext) -> NodeEmission:
    operand = context.require_input(1)
    source = context.require_input(0).shape
    result = context.require_output(0).shape
    if context.node.op_type == "Reshape":
        # Equal element counts are verified by the caller, so any single -1
        # is uniquely determined when the other extents have a nonzero product.
        count = len(result)
        name = f"{context.prefix}_check_reshape"
        code = _RESHAPE
        args = [
            operand.expr,
            str(int(context.attribute("allowzero", 0))),
            str(len(source)),
            extents(source),
            str(len(result)),
            extents(result),
        ]
    else:
        larger, smaller = (
            (source, result) if context.node.op_type == "Squeeze" else (result, source)
        )
        count = len(larger) - len(smaller)
        name = f"{context.prefix}_check_singletons"
        code = _SINGLETONS
        args = [
            operand.expr,
            str(count),
            str(len(larger)),
            extents(larger),
            extents(smaller),
        ]
    if operand.elem_type != TensorProto.INT64 or operand.shape != (count,):
        raise CompileError(
            f"Node `{context.label}`: expected an int64 vector of length {count} for `{operand.name}`."
        )
    return NodeEmission(
        functions=(CFunction(name, code.substitute(name=name)),),
        statements=(checked_call(context, name, args),),
    )
