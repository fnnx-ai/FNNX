"""Casts: converting a tensor's values to another element type, or reading its bits as one."""

from __future__ import annotations

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import (
    BINARY_FORMATS,
    C_TYPES,
    E8M0,
    FLOAT_TYPES,
    SUBBYTE_INTS,
    STORAGE_TYPES,
    UNSIGNED_TYPES,
    c_type,
    element_bits,
    element_type_name,
)
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    copy_tensor,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.legacy_math import validate_legacy_math
from fnnx.extras.compilers.c.onnx.ops.axes import checked_call
from fnnx.extras.compilers.c.onnx.ops.broadcast import elementwise
from fnnx.extras.compilers.c.onnx.ops.low_precision import Conversions

# Cast-1 took `to` as a type name. From revision 6 on, shape inference
# has already applied the target type to the result.
_CAST_VERSIONS = (1, 6, 9, 13, 19, 21, 23, 24, 25, 28)
_BITCAST_VERSIONS = (26,)


_NATIVE_INTS = set(C_TYPES) - FLOAT_TYPES - {TensorProto.BOOL}
_WIDE_INTS = {
    TensorProto.INT32,
    TensorProto.UINT32,
    TensorProto.INT64,
    TensorProto.UINT64,
}


def _wide_input(conversions: Conversions, elem_type: int) -> str:
    # Preserve a sticky low bit while fitting the magnitude into a double.
    # Otherwise an integer one unit either side of a tie can round twice.
    name = f"{conversions.prefix}_wide_integer"
    conversions.helpers.append(
        CFunction(
            name,
            f"""static double {name}(uint64_t magnitude)
{{
    int shift = 0;
    while (magnitude > 0xffffffu) {{
        magnitude = (magnitude >> 8) | ((magnitude & 255u) != 0u);
        shift += 8;
    }}
    return ldexp((double)magnitude, shift);
}}""",
        )
    )
    positive = f"{name}((uint64_t)x0)"
    if elem_type in UNSIGNED_TYPES:
        return positive
    return f"x0 < 0 ? -{name}(0u - (uint64_t)x0) : {positive}"


def _checked_integer_cast(context: NodeContext) -> NodeEmission:
    source = context.require_input(0)
    result = context.require_output(0)
    conversions = Conversions(context.prefix)
    decoded = conversions.read(source.elem_type, "in[i]")
    target = c_type(result.elem_type)
    name = (
        f"{context.prefix}_cast_checked_{element_type_name(source.elem_type).lower()}"
        f"_{element_type_name(result.elem_type).lower()}"
    )
    width = element_bits(result.elem_type)
    if result.elem_type in SUBBYTE_INTS:
        # Compact integer casts retain the low bits of a finite truncated value.
        valid = "isfinite(value)"
        stored = conversions.write(
            result.elem_type, f"(int)fmod(value, {1 << width}.0)"
        )
    else:
        valid = integer_range(result.elem_type, "value")
        stored = f"({target})value"
    definition = f"""static int {name}({target}* out, const {c_type(source.elem_type)}* in, size_t count)
{{
    size_t i;
    for (i = 0; i < count; ++i) {{
        const double value = trunc({decoded});
        if (!({valid})) return 1;
        out[i] = {stored};
    }}
    return 0;
}}"""
    call = checked_call(
        context, name, [result.expr, source.expr, f"{result.elem_count}u"]
    )
    return NodeEmission(
        functions=(*conversions.helpers, CFunction(name, definition)),
        statements=(call,),
    )


def integer_range(elem_type: int, value: str) -> str:
    """Check a truncated float before casting. UINT64_MAX can round up to 2**64."""
    unsigned = elem_type in UNSIGNED_TYPES
    high = 1 << (element_bits(elem_type) - int(not unsigned))
    low = 0 if unsigned else -high
    return f"{value} >= {low}.0 && {value} < {high}.0"


def integer_result(
    context: NodeContext, expression: str, helpers: list[CFunction]
) -> str:
    """Narrow unsigned arithmetic to the output tensor's integer representation."""
    elem_type = context.require_output(0).elem_type
    width = element_bits(elem_type)
    bits = f"(uint{width}_t)({expression})"
    if elem_type in UNSIGNED_TYPES:
        return bits
    signed = signed_integer(context.prefix, width)
    helpers.append(signed)
    return f"{signed.name}({bits})"


def signed_integer(prefix: str, width: int) -> CFunction:
    # Narrowing to unsigned is modulo 2**width. Reconstruct the signed value
    # without converting an out-of-range unsigned integer to a signed type.
    name = f"{prefix}_signed_{width}"
    return CFunction(
        name,
        f"""static int{width}_t {name}(uint{width}_t bits)
{{
    if (bits <= INT{width}_MAX) return (int{width}_t)bits;
    return (int{width}_t)(-1 - (int{width}_t)(UINT{width}_MAX - bits));
}}""",
    )


def _encode_e8m0(context: NodeContext, saturate: bool) -> CFunction:
    mode = context.string_attribute("round_mode")
    if mode not in ("up", "down", "nearest"):
        raise CompileError(f"Node `{context.label}`: invalid E8M0 round_mode `{mode}`.")
    name = f"{context.prefix}_encode_e8m0_{mode}" + ("_sat" if saturate else "")
    # frexp returns a significand in [0.5, 1). The halfway point between
    # consecutive powers of two is 0.75, and ONNX resolves ties upwards.
    rounding = {
        "up": " + (fraction > 0.5)",
        "nearest": " + (fraction >= 0.75)",
        "down": "",
    }[mode]
    fraction = "double fraction = " if rounding else "(void)"
    return CFunction(
        name,
        f"""static uint8_t {name}(double value)
{{
    int exponent;
    if (!(value >= 0.0)) return 255u;
    if (value < ldexp(1.0, -127)) return {0 if saturate else 255}u;
    if (value > ldexp(1.0, 127)) return {254 if saturate else 255}u;
    {fraction}frexp(value, &exponent);
    return (uint8_t)(exponent + 126{rounding});
}}""",
    )


def _cast(context: NodeContext) -> NodeEmission:
    if context.since_version == 1:
        validate_legacy_math(context)
    source = context.require_input(0)
    result = context.require_output(0)
    if source.elem_type == result.elem_type:
        return copy_tensor(source, result)
    reduced_float = source.elem_type in BINARY_FORMATS or source.elem_type == E8M0
    if (reduced_float or source.elem_type in FLOAT_TYPES) and (
        result.elem_type in _NATIVE_INTS or result.elem_type in SUBBYTE_INTS
    ):
        return _checked_integer_cast(context)
    conversions = Conversions(context.prefix)
    value = conversions.read(source.elem_type, "x0")
    if (
        result.elem_type in (TensorProto.BFLOAT16, E8M0)
        and source.elem_type in _WIDE_INTS
    ):
        value = _wide_input(conversions, source.elem_type)
    variant = ""
    if result.elem_type == TensorProto.BOOL:
        value = f"({value} != 0)"
        variant = "_to_bool"
    if (
        source.elem_type in _NATIVE_INTS
        and result.elem_type in _NATIVE_INTS - UNSIGNED_TYPES
        and element_bits(source.elem_type) >= element_bits(result.elem_type)
    ):
        width = element_bits(result.elem_type)
        signed = signed_integer(context.prefix, width)
        conversions.helpers.append(signed)
        value = f"{signed.name}((uint{width}_t)x0)"
        variant = "_signed"
    fmt = BINARY_FORMATS.get(result.elem_type)
    is_float8 = result.elem_type == E8M0 or (fmt is not None and fmt.bits == 8)
    saturate = is_float8 and bool(context.attribute("saturate", 1))
    if saturate:
        variant = "_sat"
    if result.elem_type == E8M0:
        encode = _encode_e8m0(context, saturate)
        conversions.helpers.append(encode)
        variant += "_" + context.string_attribute("round_mode")
        expression = f"{encode.name}({value})"
    else:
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
