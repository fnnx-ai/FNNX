"""Portable C99 conversions for ONNX binary formats stored as raw bits."""

from __future__ import annotations

from fnnx.extras.compilers.c.onnx.dtypes import (
    BINARY_FORMATS,
    c_type,
    element_type_name,
)
from fnnx.extras.compilers.c.onnx.kernels import CFunction


def decoder(prefix: str, elem_type: int) -> CFunction:
    fmt = BINARY_FORMATS[elem_type]
    name = f"{prefix}_decode_{element_type_name(elem_type).lower()}"
    sign = 1 << (fmt.bits - 1)
    unit = 1 << fmt.fraction
    special = ""
    if fmt.unsigned_zero:
        special = f"    if (bits == {sign}u) return -NAN;\n"
    elif fmt.has_infinity:
        special = f"""    if (magnitude > {fmt.largest}u) {{
        value = magnitude == {fmt.largest + 1}u ? INFINITY : NAN;
        return (bits & {sign}u) ? -value : value;
    }}
"""
    elif fmt.bits == 8:
        special = f"    if (magnitude > {fmt.largest}u) return (bits & {sign}u) ? -NAN : NAN;\n"
    return CFunction(
        name,
        f"""static double {name}({c_type(elem_type)} bits)
{{
    unsigned magnitude = bits & {sign - 1}u;
    unsigned mantissa = magnitude & {unit - 1}u;
    int exponent = (int)(magnitude >> {fmt.fraction});
    double value;
{special}    if (exponent == 0) exponent = 1;
    else mantissa += {unit}u;
    value = ldexp((double)mantissa, exponent - {fmt.bias + fmt.fraction});
    return (bits & {sign}u) ? -value : value;
}}""",
    )


def encoder(prefix: str, elem_type: int, saturate: bool) -> CFunction:
    fmt = BINARY_FORMATS[elem_type]
    name = f"{prefix}_encode_{element_type_name(elem_type).lower()}"
    sign = 1 << (fmt.bits - 1)
    if fmt.has_infinity:
        nan = f"sign | {fmt.largest + 1 + (1 << (fmt.fraction - 1))}u"
        overflow = f"sign | {fmt.largest + 1}u"
    elif fmt.unsigned_zero:
        nan = overflow = f"{sign}u"
    elif fmt.bits == 4:
        # E2M1 has no NaN or infinity. Match the reference conversion to signed zero.
        nan = f"sign ^ {sign}u"
        overflow = f"sign | {fmt.largest}u"
    else:
        nan = overflow = f"sign | {fmt.largest + 1}u"
    if fmt.bits == 8 and saturate:
        name += "_sat"
        overflow = f"sign | {fmt.largest}u"

    # Round the nonnegative significand once to nearest-even. With the hidden
    # bit included, adding it to (exponent - 1) propagates a carry naturally.
    storage = c_type(elem_type)
    zero = "0u" if fmt.unsigned_zero else "sign"
    underflow = "    if (!magnitude) return 0u;\n" if fmt.unsigned_zero else ""
    return CFunction(
        name,
        f"""static {storage} {name}(double value)
{{
    unsigned sign = signbit(value) ? {sign}u : 0u;
    unsigned mantissa, magnitude;
    int exponent;
    double scaled, fraction;
    if (isnan(value)) return ({storage})({nan});
    if (isinf(value)) return ({storage})({overflow});
    if (value == 0.0) return ({storage}){zero};
    (void)frexp(value, &exponent);
    exponent += {fmt.bias - 1};
    if (exponent > {fmt.largest >> fmt.fraction}) return ({storage})({overflow});
    if (exponent < 1) exponent = 1;
    scaled = ldexp(fabs(value), {fmt.bias + fmt.fraction} - exponent);
    mantissa = (unsigned)scaled;
    fraction = scaled - (double)mantissa;
    if (fraction > 0.5 || (fraction == 0.5 && (mantissa & 1u))) ++mantissa;
    magnitude = ((unsigned)(exponent - 1) << {fmt.fraction}) + mantissa;
    if (magnitude > {fmt.largest}u) return ({storage})({overflow});
{underflow}    return ({storage})(sign | magnitude);
}}""",
    )
