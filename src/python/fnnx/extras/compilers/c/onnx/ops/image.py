"""Checked image decoders with a fixed HWC output contract."""

from __future__ import annotations

import sys
from string import Template

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    ScratchBuffer,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.axes import checked_call, kernel_name
from fnnx.extras.compilers.c.onnx.ops.png import (
    MIN_PNG_BYTES,
    PNG,
    PNG_TABLE_WORDS,
)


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


_TIFF_VALUE = Template("""\
static uint32_t $tiff_value(const uint8_t* field, size_t unit, int little)
{
    return unit == 2 ? $read16(field, little) : $read32(field, little);
}""")


_TIFF = Template("""\
static int $tiff(uint8_t* out, const uint8_t* x, size_t n,
                 size_t height, size_t width, int format)
{
    int little = x[0] == 73;
    uint32_t directory, tags, last = 0, w = 0, h = 0, photo = 3, samples = 1;
    uint32_t rows = UINT32_MAX, bit_count = 0, sample_count = 0;
    uint32_t offset_count = 0, size_count = 0;
    const uint8_t *offsets = NULL, *sizes = NULL, *entry;
    size_t i, strips, remaining = height, offset_unit = 0, size_unit = 0;
    if (n < 14 || $read16(x + 2, little) != 42) return 1;
    directory = $read32(x + 4, little);
    if (directory < 8 || directory % 2 || directory > n - 6) return 1;
    tags = $read16(x + directory, little);
    if (tags > (n - directory - 6) / 12) return 1;
    entry = x + directory + 2;
    for (i = 0; i < tags; ++i, entry += 12) {
        uint32_t tag = $read16(entry, little), type = $read16(entry + 2, little);
        uint32_t count = $read32(entry + 4, little), value;
        size_t unit, k;
        const uint8_t* values = entry + 8;
        if (tag <= last) return 1;
        last = tag;
        switch (tag) {
        case 256: case 257: case 258: case 259: case 262: case 266: case 273:
        case 274: case 277: case 278: case 279: case 284: case 317: case 339:
            break;
        case 322: case 323: case 324: case 325: case 338:
            return 1; /* Tiles and extra samples. */
        default:
            continue;
        }
        if (type != 3 && type != 4) return 1;
        unit = type == 3 ? 2 : 4;
        if (!count || count > n / unit) return 1;
        if (count * unit > 4) {
            uint32_t offset = $read32(values, little);
            if (offset < 8 || offset % 2 || offset > n - count * unit) return 1;
            values = x + offset;
        }
        if (tag == 273) {
            offsets = values;
            offset_unit = unit;
            offset_count = count;
        } else if (tag == 279) {
            sizes = values;
            size_unit = unit;
            size_count = count;
        } else if (tag == 258 || tag == 339) {
            if (count > 3) return 1;
            for (k = 0; k < count; ++k) {
                if ($tiff_value(values + k * unit, unit, little) != (tag == 258 ? 8u : 1u))
                    return 1;
            }
            if (tag == 258) bit_count = count;
            else sample_count = count;
        } else {
            if (count != 1) return 1;
            value = $tiff_value(values, unit, little);
            switch (tag) {
            case 256: w = value; break;
            case 257: h = value; break;
            case 262: photo = value; break;
            case 277: samples = value; break;
            case 278: rows = value; break;
            default:
                /* Uncompressed, upright, MSB first, chunky and no prediction. */
                if (value != 1) return 1;
            }
        }
    }
    if ($read32(entry, little) || !offsets || !sizes || w != width || h != height
        || !rows || photo > 2 || samples != (photo == 2 ? 3u : 1u)
        || bit_count != samples || (sample_count && sample_count != samples)
        || height > SIZE_MAX / width / samples) return 1;
    strips = 1 + (height - 1) / rows;
    if (offset_count != strips || size_count != strips) return 1;
    for (i = 0; i < strips; ++i) {
        uint32_t offset = $tiff_value(offsets + i * offset_unit, offset_unit, little);
        uint32_t bytes = $tiff_value(sizes + i * size_unit, size_unit, little);
        size_t lines = remaining < rows ? remaining : rows, k;
        size_t pixels = width * lines;
        const uint8_t* p;
        if (offset < 8 || offset > n || bytes > n - offset || bytes != pixels * samples)
            return 1;
        p = x + offset;
        for (k = 0; k < pixels; ++k) {
            if (samples == 3) $pixel(out, format, p[0], p[1], p[2]);
            else {
                uint8_t gray = photo == 0 ? (uint8_t)(255 - p[0]) : p[0];
                $pixel(out, format, gray, gray, gray);
            }
            out += format == 1 ? 1 : 3;
            p += samples;
        }
        remaining -= lines;
    }
    return 0;
}""")


_DECODE = Template("""\
/* Nonempty fixed HWC only. Unsupported streams or dimensions return INVALID_ARGUMENT.
   Accepts uncompressed 24/32-bit BMP, P1-P6 Netpbm (PGM up to 8 bits), and
   single-page uncompressed TIFF with upright interleaved 8-bit RGB or gray strips. */
static int $decode(uint8_t* out, const uint8_t* x, size_t n,
                   size_t height, size_t width, int format$extra)
{
    if (!out || !x || n < 3 || !width || !height ||
        height > SIZE_MAX / width / (format == 1 ? 1 : 3)) return 1;
$dispatch    if (x[0] == 66 && x[1] == 77) return $bmp(out, x, n, height, width, format);
    if (x[0] == 80) return $pnm(out, x, n, height, width, format);
    if (x[0] == x[1] && (x[0] == 73 || x[0] == 77))
        return $tiff(out, x, n, height, width, format);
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
        "tiff_value": _TIFF_VALUE,
        "tiff": _TIFF,
    }
    scratch: tuple[ScratchBuffer, ...] = ()
    extra = dispatch = ""
    if source.elem_count >= MIN_PNG_BYTES and max(height, width) <= 0x7FFFFFFF:
        templates["png"] = PNG
        scratch = (
            ScratchBuffer(
                kernel_name(context, "trees"),
                TensorProto.UINT16,
                PNG_TABLE_WORDS + (height + 3) // 4,
            ),
        )
        extra = ", uint16_t* trees"
        dispatch = (
            "    /* Non-interlaced PNG8 without transparency or animation.\n"
            "       Gray to any output, RGB to RGB/BGR. Keep input separate\n"
            "       from output and discard partial output on error. */\n"
            f"    if (x[0] == 137) return {kernel_name(context, 'png')}("
            "out, x, n, height, width, format, trees);\n"
        )
    templates["decode"] = _DECODE
    names = {role: kernel_name(context, role) for role in templates}
    if scratch:
        names["decode"] += "_with_png"
    args = [
        result.expr,
        source.expr,
        str(source.elem_count),
        str(height),
        str(width),
        str(mode),
        *(buffer.symbol for buffer in scratch),
    ]
    return NodeEmission(
        tuple(
            CFunction(
                names[key],
                body.substitute(
                    names,
                    extra=extra,
                    dispatch=dispatch,
                    png_min=MIN_PNG_BYTES,
                    png_words=PNG_TABLE_WORDS,
                ),
            )
            for key, body in templates.items()
        ),
        (checked_call(context, names["decode"], args),),
        scratch=scratch,
    )


register_kernel("", "ImageDecoder", (20,), _image_decoder)
