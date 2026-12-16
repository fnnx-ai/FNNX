"""Portable C99 conversions for ONNX binary formats stored as raw bits."""

from __future__ import annotations

from dataclasses import dataclass, field

from fnnx.extras.compilers.c.onnx.dtypes import (
    BINARY_FORMATS,
    E8M0,
    SUBBYTE_INTS,
    c_type,
    element_type_name,
)
from fnnx.extras.compilers.c.onnx.kernels import CFunction


@dataclass
class Conversions:
    """Emit the storage conversions required by one kernel."""

    prefix: str
    helpers: list[CFunction] = field(default_factory=list, init=False)

    def read(self, elem_type: int, value: str) -> str:
        if elem_type in BINARY_FORMATS or elem_type == E8M0:
            decode = _decoder(self.prefix, elem_type)
            self.helpers.append(decode)
            return f"{decode.name}({value})"
        if elem_type in SUBBYTE_INTS:
            width, signed = SUBBYTE_INTS[elem_type]
            value = f"({value} & {(1 << width) - 1})"
            if signed:
                sign = 1 << (width - 1)
                return f"(({value} ^ {sign}) - {sign})"
        return value

    def operand(self, elem_type: int, value: str) -> str:
        """Promote compact floating operands to float for arithmetic."""
        if elem_type in BINARY_FORMATS:
            return f"(float){self.read(elem_type, value)}"
        return self.read(elem_type, value)

    def write(self, elem_type: int, value: str, *, saturate: bool = False) -> str:
        if elem_type in BINARY_FORMATS:
            encode = _encoder(self.prefix, elem_type, saturate)
            self.helpers.append(encode)
            return f"{encode.name}({value})"
        if elem_type in SUBBYTE_INTS:
            width, _ = SUBBYTE_INTS[elem_type]
            return f"(uint8_t)((uint8_t){value} & {(1 << width) - 1}u)"
        return f"({c_type(elem_type)}){value}"

    def rounded(self, elem_type: int, value: str) -> str:
        return self.read(elem_type, self.write(elem_type, value))


def _decoder(prefix: str, elem_type: int) -> CFunction:
    name = f"{prefix}_decode_{element_type_name(elem_type).lower()}"
    if elem_type == E8M0:
        return CFunction(
            name,
            f"""static double {name}(uint8_t bits)
{{
    return bits == 255u ? NAN : ldexp(1.0, (int)bits - 127);
}}""",
        )
    fmt = BINARY_FORMATS[elem_type]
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


def _encoder(prefix: str, elem_type: int, saturate: bool) -> CFunction:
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
