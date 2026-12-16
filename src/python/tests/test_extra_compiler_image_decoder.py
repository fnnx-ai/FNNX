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
    assert artifact.report["memory"]["static_bytes"] == 0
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
