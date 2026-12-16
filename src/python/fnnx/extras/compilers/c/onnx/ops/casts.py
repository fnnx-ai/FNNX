"""Casts: converting a tensor's values to another element type, or reading its bits as one."""

from __future__ import annotations

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import (
    BINARY_FORMATS,
    FLOAT_TYPES,
    SUBBYTE_INTS,
    STORAGE_TYPES,
    c_type,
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
from fnnx.extras.compilers.c.onnx.ops.low_precision import decoder, encoder

# Cast-1 took `to` as a type name. From revision 6 on, shape inference
# has already applied the target type to the result.
_CAST_VERSIONS = (6, 9, 13, 19, 21, 23, 24, 25)
_BITCAST_VERSIONS = (26,)


def _cast(context: NodeContext) -> NodeEmission:
    source = context.require_input(0)
    result = context.require_output(0)
    if source.elem_type == result.elem_type:
        return copy_tensor(source, result)
    element = c_type(result.elem_type)
    value = "x0"
    functions = []
    variant = ""
    if source.elem_type in BINARY_FORMATS:
        decode = decoder(context.prefix, source.elem_type)
        functions.append(decode)
        value = f"{decode.name}(x0)"
    elif source.elem_type in SUBBYTE_INTS:
        width, signed = SUBBYTE_INTS[source.elem_type]
        value = f"(x0 & {(1 << width) - 1})"
        if signed:
            sign = 1 << (width - 1)
            value = f"(({value} ^ {sign}) - {sign})"
    if result.elem_type in BINARY_FORMATS:
        saturate = BINARY_FORMATS[result.elem_type].bits == 8 and bool(
            context.attribute("saturate", 1)
        )
        encode = encoder(context.prefix, result.elem_type, saturate)
        functions.append(encode)
        expression = f"{encode.name}({value})"
        variant = "_sat" if saturate else ""
    elif result.elem_type in SUBBYTE_INTS:
        width, _ = SUBBYTE_INTS[result.elem_type]
        if source.elem_type in FLOAT_TYPES or source.elem_type in BINARY_FORMATS:
            # Reduce to a representable signed remainder before truncating to integer.
            value = f"(isfinite({value}) ? (int)fmod({value}, {1 << width}.0) : 0)"
        expression = f"(uint8_t)((uint8_t){value} & {(1 << width) - 1}u)"
    elif result.elem_type == TensorProto.BOOL:
        expression = f"({element})({value} != 0)"
        variant = "_to_bool"
    else:
        expression = f"({element}){value}"
    if source.elem_type in STORAGE_TYPES or result.elem_type in STORAGE_TYPES:
        # Multiple distinct encodings share the same C storage type.
        variant += f"_{element_type_name(source.elem_type)}_{element_type_name(result.elem_type)}".lower()
    return elementwise(
        context,
        expression=expression,
        helpers=functions,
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
