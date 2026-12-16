"""Mel filter banks with checked spectrogram and band counts."""

from __future__ import annotations

from string import Template

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import c_type, numpy_dtype_name
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.axes import checked_call, kernel_name
from fnnx.extras.compilers.c.onnx.ops.broadcast import math_suffix

_MEL = Template("""\
static int $name($element* out, int64_t bands, int64_t dft, int64_t rate,
                 $edge lower, $edge upper, size_t rows, size_t cols)
{
    size_t i, j, left = 0, center = 0;
    if (bands <= 0 || dft <= 0 || rate <= 0 || (uint64_t)bands != cols ||
        (uint64_t)(dft / 2 + 1) != rows ||
        !(lower >= 0 && upper > lower && (double)upper <= 0.5 * (double)rate)) return 1;
    const $edge low = 2595 * log10$f(1 + lower / 700);
    const $edge high = 2595 * log10$f(1 + upper / 700);
    /* ONNX's reference spaces the triangle edges over bands + 2 intervals. */
    const $edge step = (high - low) / (($edge)bands + 2);
    for (i = 0; i < rows * cols; ++i) out[i] = 0;
    for (i = 0; i < cols + 2; ++i) {
        const double mel = (double)low + (double)i * (double)step;
        const double hz = 700.0 * (pow(10.0, mel / 2595.0) - 1.0);
        const double bin = floor(((double)dft + 1.0) * hz / (double)rate);
        if (!(bin >= 0 && bin < (double)rows)) return 1;
        const size_t right = (size_t)bin;
        if (i >= 2) {
            const size_t col = i - 2;
            for (j = left; j < center; ++j) {
                out[j * cols + col] = ($element)((double)(j - left) / (double)(center - left));
            }
            out[center * cols + col] = 1;
            for (j = center + 1; j < right; ++j) {
                out[j * cols + col] = ($element)((double)(right - j) / (double)(right - center));
            }
        }
        left = center;
        center = right;
    }
    return 0;
}""")


def _mel(context: NodeContext) -> NodeEmission:
    operands = [context.require_input(i) for i in range(5)]
    result = context.require_output(0)
    integer = operands[0].elem_type
    edge = operands[3].elem_type
    if (
        len(context.inputs) != 5
        or any(operand.shape for operand in operands)
        or integer not in (TensorProto.INT32, TensorProto.INT64)
        or edge not in (TensorProto.FLOAT, TensorProto.DOUBLE)
        or any(operand.elem_type != integer for operand in operands[:3])
        or operands[4].elem_type != edge
        or len(result.shape) != 2
        or result.elem_type != context.int_attribute("output_datatype")
        or result.elem_type == TensorProto.BOOL
    ):
        raise CompileError(
            f"Node `{context.label}`: invalid MelWeightMatrix scalar types or output matrix."
        )
    name = kernel_name(
        context, numpy_dtype_name(edge), numpy_dtype_name(result.elem_type)
    )
    definition = _MEL.substitute(
        name=name,
        element=c_type(result.elem_type),
        edge=c_type(edge),
        f=math_suffix(edge),
    )
    args = [
        result.expr,
        *(f"{value.expr}[0]" for value in operands),
        *(str(size) for size in result.shape),
    ]
    return NodeEmission(
        (CFunction(name, definition),), (checked_call(context, name, args),)
    )


register_kernel("", "MelWeightMatrix", (17,), _mel)
