import struct
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto as T, helper

from fnnx.extras.compilers.c import CompileError, compile_onnx
from fnnx.extras.compilers.c.errors import HarnessError


def _model(size: int, shape: tuple[int, ...], mode: str = "RGB") -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("ImageDecoder", ["x"], ["y"], pixel_format=mode)],
            "photo",
            [helper.make_tensor_value_info("x", T.UINT8, [size])],
            [helper.make_tensor_value_info("y", T.UINT8, shape)],
        ),
        opset_imports=[helper.make_opsetid("", 20)],
    )


def _decode(
    tmp_path: Path, payload: bytes, shape: tuple[int, ...], mode: str = "RGB"
) -> np.ndarray:
    artifact = compile_onnx(_model(len(payload), shape, mode), tmp_path)
    # PNG is possible only once the fixed input can hold its envelope.
    scratch = 706 + 2 * ((shape[0] + 3) // 4) if len(payload) >= 65 else 0
    assert artifact.report["memory"]["static_bytes"] == scratch
    assert artifact.report["entrypoint"]["outputs"][0]["bytes"] == int(np.prod(shape))
    result = artifact.load().run(x=np.frombuffer(payload, np.uint8))["y"]
    assert isinstance(result, np.ndarray)
    return result


def _bmp(pixels: np.ndarray, top_down: bool, bits: int) -> bytes:
    h, w, _ = pixels.shape
    rows = pixels if top_down else pixels[::-1]
    bgr = rows[:, :, ::-1]
    if bits == 32:
        bgr = np.pad(bgr, ((0, 0), (0, 0), (0, 1)), constant_values=73)
    padding = b"\xfc" * ((-w * (bits // 8)) % 4)
    data = b"".join(row.tobytes() + padding for row in bgr)
    header = struct.pack("<2sIII", b"BM", 54 + len(data), 0, 54)
    dib = struct.pack("<IiiHH", 40, w, -h if top_down else h, 1, bits)
    return header + dib + bytes(24) + data


@pytest.mark.parametrize("top_down", [False, True])
@pytest.mark.parametrize("bits", [24, 32])
@pytest.mark.parametrize("mode", ["RGB", "BGR", "Grayscale"])
def test_bmp_orientation_padding_and_luma(
    tmp_path: Path, top_down: bool, bits: int, mode: str
) -> None:
    rgb = np.array(
        [
            [[255, 0, 0], [0, 255, 0], [0, 0, 255], [0, 0, 0], [255, 255, 255]],
            [
                [16, 182, 113],
                [45, 215, 60],
                [145, 185, 75],
                [31, 11, 191],
                [210, 37, 228],
            ],
        ],
        np.uint8,
    )
    # Pillow 11.1 convert("L") results, including the exact half-step at (210,37,228).
    gray = np.array([[76, 150, 29, 0, 255], [125, 147, 161, 37, 111]], np.uint8)
    expected = {"RGB": rgb, "BGR": rgb[:, :, ::-1], "Grayscale": gray[:, :, None]}[mode]
    output = _decode(tmp_path, _bmp(rgb, top_down, bits), expected.shape, mode)
    np.testing.assert_array_equal(output, expected)


@pytest.mark.parametrize(
    ("payload", "pixels"),
    [
        (
            b"P1\n# comment\n5 2\n01001\n11 01 0",
            [255, 0, 255, 255, 0, 0, 0, 255, 0, 255],
        ),
        (b"P4\n5 2\n\x4f\xd7", [255, 0, 255, 255, 0, 0, 0, 255, 0, 255]),
        (
            b"P2 5 2\n10\n0 1 2 3# row\n4 5 6 7 8 9",
            [0, 26, 51, 76, 102, 128, 153, 178, 204, 230],
        ),
        (
            b"P5 5 2\n255\n\n\x20#\x00\xff\x04\x09\x0b\x0c\x0d",
            [10, 32, 35, 0, 255, 4, 9, 11, 12, 13],
        ),
    ],
)
def test_netpbm_gray_and_bitmap(
    tmp_path: Path, payload: bytes, pixels: list[int]
) -> None:
    rgb = np.repeat(np.array(pixels, np.uint8).reshape(2, 5, 1), 3, axis=2)
    np.testing.assert_array_equal(_decode(tmp_path, payload, rgb.shape), rgb)


@pytest.mark.parametrize("encoding", ["P3", "P6"])
@pytest.mark.parametrize("maximum", [7, 10, 255, 1023, 65535])
def test_pixmap_rescaling(tmp_path: Path, encoding: str, maximum: int) -> None:
    rng = np.random.default_rng(128)
    values = rng.integers(0, maximum + 1, (4, 7, 3))
    if encoding == "P3":
        payload = " ".join(map(str, values.flat)).encode()
    else:
        payload = values.astype("u1" if maximum < 256 else ">u2").tobytes()
    header = f"{encoding}\n7 # a\n4\n{maximum}\n".encode()
    expected = np.rint(values * 255 / maximum).astype(np.uint8)
    np.testing.assert_array_equal(
        _decode(tmp_path, header + payload, expected.shape), expected
    )


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"BM",
        b"BM" + bytes(60),
        b"P1 3 2 01",
        b"P2 3 2 10 0 1 2 3 4 11",
        b"P3\n3 2\n0\n",
        b"P4 3 2\n\x00",
        b"P5\n3 2\n65535\n" + bytes(12),
        b"P6 3 2 255\n" + bytes(17),
        b"P6 2 3 255\n" + bytes(18),
        b"P6 4294967299 2 255\n" + bytes(18),
        b"P6 3 2 255!" + bytes(18),
        b"P7\nWIDTH 3",
        b"\x89PNG\r\n\x1a\n",
        b"\xff\xd8\xff\xe0",
        b"RIFF....WEBP",
        b"\x00\x00\x00\x0cjP  ",
    ],
)
def test_invalid_or_unavailable_stream_returns_error(
    tmp_path: Path, payload: bytes
) -> None:
    with pytest.raises(HarnessError, match="status 1"):
        _decode(tmp_path, payload, (2, 3, 3))


def test_bmp_checks_extents_and_offsets_before_decoding(tmp_path: Path) -> None:
    bmp = _bmp(np.zeros((2, 3, 3), np.uint8), False, 24)
    native = compile_onnx(_model(len(bmp), (2, 3, 3)), tmp_path).load()
    for pos, value in [
        (2, 53),
        (2, 999),
        (10, 55),
        (10, 0),
        (14, 0xFFFFFFFF),
        (18, 2),
        (22, 3),
        (26, 0),
        (30, 1),
        (34, 1),
    ]:
        damaged = bytearray(bmp)
        struct.pack_into("<I", damaged, pos, value)
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=np.frombuffer(damaged, np.uint8))


@pytest.mark.parametrize(
    ("shape", "mode"),
    [
        ((2, 3, 1), "RGB"),
        ((2, 3, 3), "Grayscale"),
        ((2, 3, 3), "RGBA"),
        ((2, 3), "BGR"),
    ],
)
def test_decoder_requires_fixed_matching_channels(
    tmp_path: Path, shape: tuple[int, ...], mode: str
) -> None:
    with pytest.raises(CompileError):
        compile_onnx(_model(30, shape, mode), tmp_path)


def _two_strip_image(pixels: np.ndarray, endian: str, photometric: int) -> bytes:
    h, w, samples = pixels.shape
    assert h == 3
    record_count = 10
    extra = 8 + 2 + record_count * 12 + 4
    first = extra + 6 + 8
    stride = w * samples

    def short(tag: int, *values: int) -> bytes:
        return struct.pack(
            endian + "HHIHH", tag, 3, len(values), *values, *([0] * (2 - len(values)))
        )

    entries = [
        short(256, w),
        short(257, h),
        struct.pack(endian + "HHII", 258, 3, 3, extra)
        if samples == 3
        else short(258, 8),
        short(259, 1),
        short(262, photometric),
        struct.pack(endian + "HHII", 273, 4, 2, extra + 6),
        short(277, samples),
        short(278, 2),
        short(279, 2 * stride, stride),
        short(284, 1),
    ]
    signature = b"II" if endian == "<" else b"MM"
    header = signature + struct.pack(endian + "HIH", 42, 8, record_count)
    # Store the final partial strip before the complete one.
    fields = struct.pack(endian + "HHHII", 8, 8, 8, first + stride, first)
    return (
        header
        + b"".join(entries)
        + bytes(4)
        + fields
        + bytes(pixels[2])
        + bytes(pixels[:2])
    )


@pytest.mark.parametrize("endian", ["<", ">"])
@pytest.mark.parametrize("photometric", [0, 1, 2])
def test_tiff_reads_offsets_in_both_byte_orders(
    tmp_path: Path, endian: str, photometric: int
) -> None:
    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 256, (3, 7, 3 if photometric == 2 else 1), dtype=np.uint8)
    expected = pixels if photometric else 255 - pixels
    if photometric != 2:
        expected = np.repeat(expected, 3, axis=2)
    payload = _two_strip_image(pixels, endian, photometric)
    result = _decode(tmp_path, payload, expected.shape, "BGR")
    np.testing.assert_array_equal(result, expected[:, :, ::-1])


def test_tiff_rejects_bad_tags_and_inconsistent_strips(tmp_path: Path) -> None:
    payload = _two_strip_image(np.zeros((3, 2, 3), np.uint8), "<", 2)
    native = compile_onnx(_model(len(payload), (3, 2, 3)), tmp_path).load()
    wrong = [
        (2, "H", 43),
        (4, "I", 0xFFFFFFFF),
        (8, "H", 65535),
        (10 + 2 * 12 + 8, "I", len(payload)),
        (10 + 3 * 12 + 8, "H", 5),
        (10 + 5 * 12 + 4, "I", 0xFFFFFFFF),
        (10 + 7 * 12 + 8, "H", 0),
        (10 + 8 * 12 + 10, "H", 1),
        (10 + 9 * 12 + 8, "H", 2),
        (130, "I", 8),
        (134, "H", 16),
        (140, "I", 0xFFFFFFFE),
    ]
    for pos, code, value in wrong:
        damaged = bytearray(payload)
        struct.pack_into("<" + code, damaged, pos, value)
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=np.frombuffer(damaged, np.uint8))
