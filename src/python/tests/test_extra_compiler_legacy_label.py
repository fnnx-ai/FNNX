from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto as T, helper

from fnnx.extras.compilers.c import CompileError, compile_onnx

_DOMAIN = "ai.onnx.ml"


def _encoder(
    version: int, dtype: int, shape: tuple[int, ...], **attrs: Any
) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("LabelEncoder", ["x"], ["y"], domain=_DOMAIN, **attrs)],
            "labels",
            [helper.make_tensor_value_info("x", dtype, shape)],
            [helper.make_empty_tensor_value_info("y")],
        ),
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid(_DOMAIN, version),
        ],
    )


def test_label_encoder_one_indices_and_default(tmp_path: Path) -> None:
    x = np.array([["a", "a\0", "é"], ["é", "a", ""]], dtype=object)
    model = _encoder(
        1, T.STRING, x.shape, classes_strings=["a\0", "é", ""], default_int64=-27
    )
    result = compile_onnx(model, tmp_path).load().run(x=x)["y"]
    assert result.dtype == np.int64
    np.testing.assert_array_equal(result, [[-27, 0, 1], [1, -27, 2]])


@pytest.mark.parametrize("version", [2, 3])
def test_label_encoder_two_compares_bits(tmp_path: Path, version: int) -> None:
    x = np.array(
        [0, 0x80000000, 0x7FC00001, 0x7FC00002, 0x7FC00003, 0x3F800000], np.uint32
    ).view(np.float32)
    model = _encoder(
        version,
        T.FLOAT,
        x.shape,
        keys_floats=x[:4].tolist(),
        values_int64s=[9, -7, 11, 45],
    )
    result = compile_onnx(model, tmp_path).load().run(x=x)["y"]
    np.testing.assert_array_equal(result, [9, -7, 11, 45, -1, -1])


def test_label_encoder_two_preserves_wide_integer_keys(tmp_path: Path) -> None:
    x = np.array([2**61, 2**61 - 1, 2**61 + 1], np.int64)
    model = _encoder(
        2,
        T.INT64,
        x.shape,
        keys_int64s=[2**61 + 1, 2**61 - 1],
        values_floats=[1.25, -2.5],
    )
    result = compile_onnx(model, tmp_path).load().run(x=x)["y"]
    assert result.dtype == np.float32
    assert np.signbit(result[0])
    np.testing.assert_array_equal(result, [-0.0, -2.5, 1.25])


def test_label_encoder_two_string_to_float_scalar(tmp_path: Path) -> None:
    model = _encoder(
        2,
        T.STRING,
        (),
        keys_strings=["🦊", "fox"],
        values_floats=[5.0, -2.0],
        default_float=1.5,
    )
    native = compile_onnx(model, tmp_path).load()
    for word, expected in [("fox", -2.0), ("🦊", 5.0), ("dog", 1.5)]:
        result = native.run(x=np.array(word, object))["y"]
        assert result.shape == ()
        assert result.item() == expected


@pytest.mark.parametrize(
    "version,dtype,attrs",
    [
        (1, T.STRING, dict(classes_strings=["a"])),
        (
            1,
            T.STRING,
            dict(classes_strings=["a"], default_int64=-1, default_string="?"),
        ),
        (1, T.STRING, dict(classes_strings=["a", "a"], default_int64=-1)),
        (1, T.STRING, dict(keys_strings=["a"], values_int64s=[2], default_int64=-1)),
        (1, T.INT64, dict(classes_strings=["a"], default_string="unknown")),
        (2, T.INT64, dict(keys_int64s=[1, 1], values_int64s=[2, 3])),
        (2, T.INT64, dict(keys_int64s=[1, 2], values_int64s=[2])),
        (2, T.INT64, dict(keys_int64s=[1], values_int64s=[2], default_float=1.0)),
        (2, T.INT64, dict(keys_int64s=[1], values_strings=["a"])),
        (2, T.INT64, dict(keys_floats=[1.0], values_int64s=[2])),
        (
            2,
            T.FLOAT,
            dict(
                keys_floats=[1.0],
                values_int64s=[2],
                default_tensor=helper.make_tensor("d", T.INT64, [], [1]),
            ),
        ),
    ],
)
def test_legacy_label_encoder_rejects_malformed_or_unsupported_tables(
    tmp_path: Path, version: int, dtype: int, attrs: dict[str, Any]
) -> None:
    with pytest.raises(CompileError):
        compile_onnx(_encoder(version, dtype, (3,), **attrs), tmp_path)
