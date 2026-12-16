import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import TensorProto as T, helper
from test_extra_compiler_image_decoder import _decode, _model

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import HarnessError

_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _chunk(tag: bytes, data: bytes = b"") -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data))
    )


def _header(
    width: int, height: int, color: int, depth: int = 8, interlace: int = 0
) -> bytes:
    return _chunk(
        b"IHDR", struct.pack(">IIBBBBB", width, height, depth, color, 0, 0, interlace)
    )


def _filtered(pixels: np.ndarray) -> bytes:
    rows = bytearray()
    for i, row in enumerate(pixels.astype(np.int32)):
        above = np.zeros_like(row) if i == 0 else pixels[i - 1].astype(np.int32)
        left = np.pad(row[:-1], ((1, 0), (0, 0)))
        corner = np.pad(above[:-1], ((1, 0), (0, 0)))
        candidates = np.stack((left, above, corner))
        distances = np.abs(left + above - corner - candidates)
        paeth = np.take_along_axis(
            candidates, distances.argmin(axis=0, keepdims=True), axis=0
        )[0]
        predictors = (0, left, above, (left + above) // 2, paeth)
        rows.append(i % 5)
        rows.extend((row - predictors[i % 5]).astype(np.uint8).tobytes())
    return bytes(rows)


def _png(pixels: np.ndarray, compressed: bytes, split: int) -> bytes:
    height, width, channels = pixels.shape
    # Include an empty IDAT and split the stream across arbitrary byte boundaries.
    blocks = b"".join(
        _chunk(b"IDAT", compressed[i : i + split])
        for i in range(0, len(compressed), split)
    )
    palette = _chunk(b"PLTE", b"\x12\x34\x56") if channels == 3 else b""
    return (
        _SIGNATURE
        + _header(width, height, 0 if channels == 1 else 2)
        + palette
        + _chunk(b"IDAT")
        + blocks
        + _chunk(b"IDAT")
        + _chunk(b"tEXt", b"source\x00test")
        + _chunk(b"IEND")
    )


@pytest.mark.parametrize(
    ("channels", "mode"),
    [(1, "RGB"), (1, "BGR"), (1, "Grayscale"), (3, "RGB"), (3, "BGR")],
)
@pytest.mark.parametrize("block", [0, 1, 2])
def test_png_chunk_boundaries_filters_and_blocks(
    tmp_path: Path, channels: int, mode: str, block: int
) -> None:
    pixels = np.arange(19 * 37 * channels, dtype=np.uint8).reshape(19, 37, channels)
    source = _filtered(pixels)
    strategy = (zlib.Z_DEFAULT_STRATEGY, zlib.Z_FIXED, zlib.Z_HUFFMAN_ONLY)[block]
    encoder = zlib.compressobj(0 if block == 0 else 6, strategy=strategy)
    compressed = encoder.compress(source) + encoder.flush()
    assert (compressed[2] >> 1) & 3 == block
    payload = _png(pixels, compressed, 1)
    expected = pixels
    if mode != "Grayscale" and channels == 1:
        expected = np.repeat(pixels, 3, axis=2)
    if mode == "BGR":
        expected = expected[:, :, ::-1]
    result = _decode(tmp_path, payload, expected.shape, mode)
    np.testing.assert_array_equal(result, expected)


def test_png_overlapping_matches_multiple_blocks_and_large_history(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(814)
    base = rng.integers(0, 256, (10, 509, 3), dtype=np.uint8)
    pixels = np.concatenate((base, base, np.zeros_like(base), base, base))
    source = _filtered(pixels)
    encoder = zlib.compressobj(9)
    compressed = (
        encoder.compress(source[:16000])
        + encoder.flush(zlib.Z_SYNC_FLUSH)
        + encoder.compress(source[16000:])
        + encoder.flush()
    )
    payload = _png(pixels, compressed, 73)
    np.testing.assert_array_equal(_decode(tmp_path, payload, pixels.shape), pixels)


def test_png_grayscale_output_requires_gray_input(tmp_path: Path) -> None:
    pixels = np.zeros((1, 1, 3), dtype=np.uint8)
    payload = _png(pixels, zlib.compress(_filtered(pixels)), 3)
    with pytest.raises(HarnessError, match="status 1"):
        _decode(tmp_path, payload, (1, 1, 1), "Grayscale")


def _sized_stream(
    compressed: bytes,
    *,
    header: bytes = _header(3, 2, 2),
    before: bytes = b"",
    after: bytes = b"",
    trailer: bytes = _chunk(b"IEND"),
) -> bytes:
    chunks = before + _chunk(b"IDAT", compressed) + after + trailer
    room = 256 - len(_SIGNATURE + header + chunks) - 12
    return _SIGNATURE + header + _chunk(b"vpAg", bytes(room)) + chunks


def test_png_rejects_bad_envelopes_and_reuses_scratch_after_failure(
    tmp_path: Path,
) -> None:
    pixels = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    raw = _filtered(pixels)
    stream = zlib.compress(raw)
    valid = _sized_stream(stream)
    native = compile_onnx(_model(len(valid), pixels.shape), tmp_path).load()
    wrong = [
        _sized_stream(stream, header=_header(3, 3, 2)),
        _sized_stream(stream, header=_header(4, 2, 2)),
        _sized_stream(stream, header=_header(3, 2, 2, depth=16)),
        _sized_stream(stream, header=_header(3, 2, 2, interlace=1)),
        _sized_stream(stream, before=_header(3, 2, 2)),
        _sized_stream(stream, before=_chunk(b"PLTE", b"\x01")),
        _sized_stream(stream, before=_chunk(b"XXXX")),
        _sized_stream(stream, before=_chunk(b"aaaa")),
        _sized_stream(stream, before=_chunk(b"a!Aa")),
        _sized_stream(stream, before=_chunk(b"acTL", bytes(8))),
        _sized_stream(stream, before=_chunk(b"tRNS", bytes(6))),
        _sized_stream(stream, after=_chunk(b"PLTE", bytes(3))),
        _sized_stream(stream, after=_chunk(b"vpAg") + _chunk(b"IDAT")),
        _sized_stream(stream, trailer=b""),
        _sized_stream(stream, trailer=_chunk(b"IEND", b"!")),
        _sized_stream(stream, trailer=_chunk(b"IEND") + b"\x00"),
        _sized_stream(stream + zlib.compress(b"")),
        _sized_stream(stream[:-1] + bytes((stream[-1] ^ 1,))),
        _sized_stream(b"\x78\x20" + stream[2:]),
        _sized_stream(b"\x78\x00" + stream[2:]),
        _sized_stream(zlib.compress(raw[:-1])),
        _sized_stream(zlib.compress(raw + b"!")),
        _sized_stream(zlib.compress(bytes(65536))),
        _sized_stream(zlib.compress(b"\x05" + raw[1:])),
        *(_sized_stream(stream[:i]) for i in range(len(stream))),
        *(_sized_stream(stream, header=_header(3, 2, t)) for t in (1, 3, 4, 5, 6, 7)),
    ]
    for pos in (0, 8, 30, 38, len(valid) - 14, len(valid) - 1):
        damaged = bytearray(valid)
        damaged[pos] ^= 0x80
        wrong.append(bytes(damaged))
    for payload in wrong:
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=np.frombuffer(payload, np.uint8))
    np.testing.assert_array_equal(
        native.run(x=np.frombuffer(valid, np.uint8))["y"], pixels
    )


def test_png_scratch_shared_by_decoder_nodes(tmp_path: Path) -> None:
    widths = [9, 3, 1]
    heights = [4, 11, 1]
    images = [
        np.arange(w * h * 3, dtype=np.uint8).reshape(h, w, 3)
        for w, h in zip(widths, heights, strict=True)
    ]
    payloads = [
        _png(pixels, zlib.compress(_filtered(pixels)), 32) for pixels in images[:2]
    ] + [b"P6 1 1 255\n" + images[2].tobytes()]
    graph = helper.make_graph(
        [helper.make_node("ImageDecoder", [f"x{i}"], [f"y{i}"]) for i in range(3)],
        "decoders",
        [
            helper.make_tensor_value_info(f"x{i}", T.UINT8, [len(data)])
            for i, data in enumerate(payloads)
        ],
        [
            helper.make_tensor_value_info(f"y{i}", T.UINT8, image.shape)
            for i, image in enumerate(images)
        ],
    )
    artifact = compile_onnx(helper.make_model(graph), tmp_path)
    assert artifact.report["memory"]["static_bytes"] == 706 + 2 * (
        (max(heights) + 3) // 4
    )
    actual = artifact.load().run(
        {f"x{i}": np.frombuffer(data, np.uint8) for i, data in enumerate(payloads)}
    )
    for i, image in enumerate(images):
        np.testing.assert_array_equal(actual[f"y{i}"], image)


def _packed_bits(fields: list[tuple[int, int]]) -> bytes:
    result = count = 0
    for value, width in fields:
        result |= value << count
        count += width
    return result.to_bytes((count + 7) // 8, "little")


def test_png_exact_deflate_window_reaches_filter_byte(tmp_path: Path) -> None:
    initial = bytes(range(256)) * 128
    stored = struct.pack("<BHH", 0, 32768, 32767) + initial
    # Fixed block, code 257 (length 3), distance 29 plus 13 one bits,
    # end-of-block. The source of this match includes the row filter.
    fixed = _packed_bits([(3, 3), (64, 7), (23, 5), (8191, 13), (0, 7)])
    raw = initial + initial[:3]
    compressed = b"\x78\x01" + stored + fixed + struct.pack(">I", zlib.adler32(raw))
    assert zlib.decompress(compressed) == raw
    pixels = np.frombuffer(raw[1:], np.uint8).reshape(1, -1, 1)
    payload = _png(pixels, compressed, 128)
    native = compile_onnx(
        _model(len(payload), pixels.shape, "Grayscale"), tmp_path
    ).load()
    result = native.run(x=np.frombuffer(payload, np.uint8))["y"]
    np.testing.assert_array_equal(result, pixels)
    # Valid header and checksum, but this zlib window is only 256 bytes.
    smaller = _png(pixels, b"\x08\x1d" + compressed[2:], 128)
    with pytest.raises(HarnessError, match="status 1"):
        native.run(x=np.frombuffer(smaller, np.uint8))


def test_png_checks_huffman_alphabets_and_match_ranges(tmp_path: Path) -> None:
    # A complete one-bit code alphabet with literals 0 and EOB, and an
    # empty distance tree. Each of the twenty filtered bytes is zero.
    prefix = [(5, 3), (0, 5), (0, 5), (14, 4)]
    alphabet = [(int(i in (3, 17)), 3) for i in range(18)]
    lengths = [(1, 1), (0, 255), (1, 1), (0, 1)]
    values = [(0, 20), (1, 1)]
    trailer = struct.pack(">I", zlib.adler32(bytes(20)))
    packed = _packed_bits(prefix + alphabet + lengths + values)
    stream = b"\x78\x01" + packed + trailer
    assert zlib.decompress(stream) == bytes(20)
    payload = _sized_stream(stream)
    native = compile_onnx(_model(len(payload), (2, 3, 3)), tmp_path).load()
    np.testing.assert_array_equal(
        native.run(x=np.frombuffer(payload, np.uint8))["y"], 0
    )

    bad = [
        [(7, 3)],  # reserved block
        [(3, 3), (99, 8)],  # reserved literal/length symbol 286
        [(3, 3), (64, 7), (0, 5)],  # distance before any output
        [(3, 3), (12, 8), (64, 7), (31, 5)],  # reserved distance 31
        prefix + [(0, 54)],  # empty code-length alphabet
        prefix + [(1, 3)] * 3 + [(0, 45)],  # oversubscribed code-length tree
        prefix
        + [(int(i in (0, 3)), 3) for i in range(18)]
        + [(1, 1)],  # initial repeat
        prefix
        + [(int(i in (2, 3)), 3) for i in range(18)]
        + [(255, 8)] * 2,  # too many lengths
        prefix + alphabet + [(1, 1), (0, 257)] + values,  # missing EOB
        prefix
        + alphabet
        + [(3, 2), (0, 254), (1, 1), (0, 1)]
        + values,  # oversubscribed literal tree
    ]
    for fields in bad:
        stream = b"\x78\x01" + _packed_bits(fields) + trailer
        with pytest.raises(zlib.error):
            zlib.decompress(stream)
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=np.frombuffer(_sized_stream(stream), np.uint8))


def test_png_decoder_present_only_for_feasible_input_capacity(tmp_path: Path) -> None:
    for size in (64, 65):
        artifact = compile_onnx(_model(size, (1, 1, 3)), tmp_path)
        header = artifact.header_path.read_text()
        assert "Discard output on error" in header
        assert ("Noninterlaced 8-bit PNG" in header) == (size >= 65)
        assert artifact.report["memory"]["arena_bytes"] == (708 if size >= 65 else 0)
        with pytest.raises(HarnessError, match="status 1"):
            artifact.load().run(x=np.zeros(size, dtype=np.uint8))
