"""Checked decoders for uncompressed images with a fixed HWC output contract."""

from __future__ import annotations

import sys
from string import Template

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.axes import checked_call, kernel_name


_PIXELS = Template("""\
static void $pixel(uint8_t* out, int format, uint8_t r, uint8_t g, uint8_t b)
{
    if (format == 1) {
        /* Rec. 601 luma, using the reference decoder's 16-bit fixed-point weights. */
        out[0] = (uint8_t)((19595UL*r + 38470UL*g + 7471UL*b + 32768UL) >> 16);
    } else {
        out[0] = format == 3 ? r : b;
        out[1] = g;
        out[2] = format == 3 ? b : r;
    }
}""")


_READ16 = Template("""\
static uint32_t $read16(const uint8_t* p, int little)
{
    return little ? p[0] | ((uint32_t)p[1] << 8) : p[1] | ((uint32_t)p[0] << 8);
}""")


_READ32 = Template("""\
static uint32_t $read32(const uint8_t* p, int little)
{
    uint32_t a = $read16(p, little), b = $read16(p + 2, little);
    return little ? a | (b << 16) : b | (a << 16);
}""")


_BMP = Template("""\
static int $bmp(uint8_t* out, const uint8_t* x, size_t n,
                size_t height, size_t width, int format)
{
    size_t row, col, stride, channels = format == 1 ? 1 : 3;
    uint32_t bytes, dib, offset, stored_height, bits, image_size;
    int top_down;
    if (n < 54) return 1;
    bytes = $read32(x + 2, 1);
    offset = $read32(x + 10, 1);
    dib = $read32(x + 14, 1);
    if ((dib != 40 && dib != 52 && dib != 56 && dib != 108 && dib != 124)
        || bytes > n || offset < 14 + dib || offset > bytes || $read32(x + 6, 1)) return 1;
    stored_height = $read32(x + 22, 1);
    top_down = stored_height > INT32_MAX;
    if (width > INT32_MAX || height > INT32_MAX || $read32(x + 18, 1) != width
        || (top_down ? (uint32_t)(0u - stored_height) : stored_height) != height) return 1;
    bits = $read16(x + 28, 1);
    if ($read16(x + 26, 1) != 1 || (bits != 24 && bits != 32)
        || $read32(x + 30, 1) != 0) return 1;
    if (width > (SIZE_MAX - 3) / (bits / 8)) return 1;
    stride = (width * (bits / 8) + 3) / 4 * 4;
    if (height > (bytes - offset) / stride) return 1;
    image_size = $read32(x + 34, 1);
    if (image_size && (image_size < height * stride || image_size > bytes - offset)) return 1;
    for (row = 0; row < height; ++row) {
        const uint8_t* p = x + offset + (top_down ? row : height - 1 - row) * stride;
        for (col = 0; col < width; ++col) {
            $pixel(out, format, p[2], p[1], p[0]);
            out += channels;
            p += bits / 8;
        }
    }
    return 0;
}""")


_SPACE = Template("""\
static int $space(uint8_t c)
{
    return c == 32 || (c >= 9 && c <= 13);
}""")


_SKIP = Template("""\
static size_t $skip(const uint8_t* x, size_t n, size_t i)
{
    while (i < n) {
        if (x[i] == 35) {
            while (i < n && x[i] != 10 && x[i] != 13) ++i;
        } else if ($space(x[i])) {
            ++i;
        } else break;
    }
    return i;
}""")


_NUMBER = Template("""\
static int $number(const uint8_t* x, size_t n, size_t* pos, uint32_t* result)
{
    uint32_t value = 0;
    size_t first = $skip(x, n, *pos), i = first;
    while (i < n && x[i] >= 48 && x[i] <= 57) {
        uint32_t digit = x[i++] - 48;
        if (value > (UINT32_MAX - digit) / 10) return 1;
        value = value * 10 + digit;
    }
    if (i == first || (i < n && x[i] != 35 && !$space(x[i]))) return 1;
    *result = value;
    *pos = i;
    return 0;
}""")


_PNM = Template("""\
static int $pnm(uint8_t* out, const uint8_t* x, size_t n,
                size_t height, size_t width, int format)
{
    int kind = x[1] - 48, bitmap = kind == 1 || kind == 4;
    size_t pos = 2, row, col, channels = format == 1 ? 1 : 3;
    uint32_t w, h, maximum = 1;
    int components = kind == 3 || kind == 6 ? 3 : 1;
    if (kind < 1 || kind > 6 || !$space(x[2])) return 1;
    if ($number(x, n, &pos, &w) || w != width ||
        $number(x, n, &pos, &h) || h != height) return 1;
    if (!bitmap && ($number(x, n, &pos, &maximum) || !maximum ||
        maximum > 65535 || (components == 1 && maximum > 255))) return 1;
    if (kind >= 4) {
        /* Consume exactly one separator: the first byte can itself be whitespace or '#'. */
        if (pos == n || !$space(x[pos])) return 1;
        ++pos;
    }
    for (row = 0; row < height; ++row) {
        for (col = 0; col < width; ++col) {
            uint8_t c[3] = {0, 0, 0};
            int k;
            if (kind == 1) {
                pos = $skip(x, n, pos);
                if (pos == n || (x[pos] != 48 && x[pos] != 49)) return 1;
                c[0] = x[pos++] == 49 ? 0 : 255;
            } else if (kind == 4) {
                if (pos == n) return 1;
                c[0] = (x[pos] & (128u >> (col % 8))) ? 0 : 255;
                if (col % 8 == 7 || col + 1 == width) ++pos;
            } else {
                for (k = 0; k < components; ++k) {
                    uint32_t value;
                    if (kind <= 3) {
                        if ($number(x, n, &pos, &value)) return 1;
                    } else if (maximum < 256) {
                        if (pos == n) return 1;
                        value = x[pos++];
                    } else {
                        if (n - pos < 2) return 1;
                        value = $read16(x + pos, 0);
                        pos += 2;
                    }
                    if (value > maximum) return 1;
                    if (maximum == 255) {
                        c[k] = (uint8_t)value;
                    } else {
                        /* Scale to one byte, rounding exact half steps to even. */
                        uint32_t scaled = value * 255;
                        uint32_t level = scaled / maximum, twice = 2 * (scaled % maximum);
                        c[k] = (uint8_t)(level + (twice > maximum ||
                            (twice == maximum && (level & 1))));
                    }
                }
            }
            if (components == 1) c[1] = c[2] = c[0];
            $pixel(out, format, c[0], c[1], c[2]);
            out += channels;
        }
    }
    return 0;
}""")


_DECODE = Template("""\
/* Nonempty fixed HWC only. Unsupported streams or dimensions return INVALID_ARGUMENT.
   Accepts uncompressed 24/32-bit BMP and P1-P6 Netpbm (PGM up to 8 bits). */
static int $decode(uint8_t* out, const uint8_t* x, size_t n,
                   size_t height, size_t width, int format)
{
    if (!out || !x || n < 3 || !width || !height ||
        height > SIZE_MAX / width / (format == 1 ? 1 : 3)) return 1;
    if (x[0] == 66 && x[1] == 77) return $bmp(out, x, n, height, width, format);
    if (x[0] == 80) return $pnm(out, x, n, height, width, format);
    return 1;
}""")


def _image_decoder(context: NodeContext) -> NodeEmission:
    source = context.require_input(0)
    result = context.require_output(0)
    formats = {b"Grayscale": 1, b"RGB": 3, b"BGR": 4}
    mode = formats.get(context.attribute("pixel_format", b"RGB"))
    if mode is None:
        raise CompileError(
            f"Node `{context.label}`: invalid ImageDecoder pixel_format."
        )
    if (
        source.elem_type != TensorProto.UINT8
        or len(source.shape) != 1
        or source.elem_count > sys.maxsize
        or result.elem_type != TensorProto.UINT8
        or len(result.shape) != 3
        or result.shape[2] != (1 if mode == 1 else 3)
        or not 0 < result.elem_count <= sys.maxsize
    ):
        raise CompileError(
            f"Node `{context.label}`: ImageDecoder requires a byte vector "
            "and a nonempty fixed uint8 HWC output matching pixel_format."
        )
    height, width, _ = result.shape
    templates = {
        "pixel": _PIXELS,
        "read16": _READ16,
        "read32": _READ32,
        "bmp": _BMP,
        "space": _SPACE,
        "skip": _SKIP,
        "number": _NUMBER,
        "pnm": _PNM,
        "decode": _DECODE,
    }
    names = {role: kernel_name(context, role) for role in templates}
    args = [
        result.expr,
        source.expr,
        str(source.elem_count),
        str(height),
        str(width),
        str(mode),
    ]
    return NodeEmission(
        tuple(
            CFunction(names[key], body.substitute(names))
            for key, body in templates.items()
        ),
        (checked_call(context, names["decode"], args),),
    )


register_kernel("", "ImageDecoder", (20,), _image_decoder)
