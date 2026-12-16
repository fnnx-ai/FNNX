"""Casts: converting a tensor's values to another element type, or reading its bits as one."""

from __future__ import annotations

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import (
    BINARY_FORMATS,
    FLOAT_TYPES,
    SUBBYTE_INTS,
    STORAGE_TYPES,
    element_bits,
    element_type_name,
)
from fnnx.extras.compilers.c.onnx.kernels import (
    NodeContext,
    NodeEmission,
    copy_tensor,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.broadcast import elementwise
from fnnx.extras.compilers.c.onnx.ops.low_precision import Conversions

# Cast-1 took `to` as a type name. From revision 6 on, shape inference
# has already applied the target type to the result.
_CAST_VERSIONS = (6, 9, 13, 19, 21, 23, 24, 25)
_BITCAST_VERSIONS = (26,)


def _cast(context: NodeContext) -> NodeEmission:
    source = context.require_input(0)
    result = context.require_output(0)
    if source.elem_type == result.elem_type:
        return copy_tensor(source, result)
    conversions = Conversions(context.prefix)
    value = conversions.read(source.elem_type, "x0")
    variant = ""
    if result.elem_type == TensorProto.BOOL:
        value = f"({value} != 0)"
        variant = "_to_bool"
    if result.elem_type in SUBBYTE_INTS and (
        source.elem_type in FLOAT_TYPES or source.elem_type in BINARY_FORMATS
    ):
        # Reduce to a representable signed remainder before truncating to integer.
        width, _ = SUBBYTE_INTS[result.elem_type]
        value = f"(isfinite({value}) ? (int)fmod({value}, {1 << width}.0) : 0)"
    fmt = BINARY_FORMATS.get(result.elem_type)
    saturate = (
        fmt is not None and fmt.bits == 8 and bool(context.attribute("saturate", 1))
    )
    if saturate:
        variant = "_sat"
    expression = conversions.write(result.elem_type, value, saturate=saturate)
    if source.elem_type in STORAGE_TYPES or result.elem_type in STORAGE_TYPES:
        # Multiple distinct encodings share the same C storage type.
        variant += f"_{element_type_name(source.elem_type)}_{element_type_name(result.elem_type)}".lower()
    return elementwise(
        context,
        expression=expression,
        helpers=conversions.helpers,
        operands=(source,),
        result=result,
        variant=variant,
    )


def _bitcast(context: NodeContext) -> NodeEmission:
    source = context.require_input(0)
    result = context.require_output(0)
    if element_bits(source.elem_type) != element_bits(result.elem_type):
        raise CompileError(
            f"Node `{context.label}`: BitCast requires equal bit widths, got "
            f"`{element_type_name(source.elem_type)}` and "
            f"`{element_type_name(result.elem_type)}`."
        )
    if result.elem_type == TensorProto.BOOL:
        raise CompileError(
            f"Node `{context.label}`: BitCast to `BOOL` is not supported by the C "
            "compiler; a boolean tensor is emitted as bytes holding 0 or 1, which the "
            f"bits of a `{element_type_name(source.elem_type)}` need not be."
        )
    return copy_tensor(source, result)


register_kernel("", "Cast", _CAST_VERSIONS, _cast)
register_kernel("", "BitCast", _BITCAST_VERSIONS, _bitcast)
