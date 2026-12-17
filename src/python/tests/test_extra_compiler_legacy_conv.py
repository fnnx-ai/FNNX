from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, defs, helper
from onnx.defs import get_schema

from fnnx.extras.compilers.c import CompileError, compile_onnx


@pytest.mark.parametrize("op", ["Conv", "ConvTranspose"])
def test_convolution_schema_compatibility(op: str) -> None:
    first, revised, current = [get_schema(op, v) for v in (1, 11, 22)]
    for older in (first, revised):
        assert [(a.name, a.type_str, a.option) for a in older.inputs] == [
            (a.name, a.type_str, a.option) for a in current.inputs
        ]
        assert set(older.attributes) == set(current.attributes)
        for key, old in older.attributes.items():
            new = current.attributes[key]
            assert old.type == new.type and old.required == new.required
            assert old.default_value == new.default_value
    assert revised.doc == current.doc
    assert all(
        a.description == current.attributes[k].description
        for k, a in revised.attributes.items()
    )
    old_types = set(first.type_constraints[0].allowed_type_strs)
    assert old_types == set(revised.type_constraints[0].allowed_type_strs)
    if current.since_version == 22:
        assert old_types | {"tensor(bfloat16)"} == set(
            current.type_constraints[0].allowed_type_strs
        )
    assert (
        first.attributes["auto_pad"].description
        != revised.attributes["auto_pad"].description
    )
    if op == "ConvTranspose":
        assert first.doc != revised.doc


def _model(
    op: str, opset: int, shape: tuple[int, ...], filters: tuple[int, ...], **attrs: Any
) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [helper.make_node(op, ["x", "w"], ["y"], **attrs)],
            "legacy",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, shape),
                helper.make_tensor_value_info("w", TensorProto.FLOAT, filters),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        ),
        opset_imports=[helper.make_opsetid("", opset)],
    )


@pytest.mark.parametrize(
    "opset", [v for v in [1, 6, 10, 11, 21, 22] if v <= defs.onnx_opset_version()]
)
def test_grouped_dilated_convolution_and_its_transpose(
    tmp_path: Path, opset: int
) -> None:
    filters = (6, 2, 3)
    attrs = dict(group=2, strides=[2], dilations=[2], pads=[1, 2])
    conv = _model("Conv", opset, (1, 4, 9), filters, **attrs)
    transpose = _model(
        "ConvTranspose", opset, (1, 6, 4), filters, output_padding=[1], **attrs
    )
    forward = compile_onnx(conv, tmp_path / "conv").load()
    backward = compile_onnx(transpose, tmp_path / "transpose").load()

    rng = np.random.default_rng(358)
    x = rng.integers(-4, 5, size=(1, 4, 9)).astype(np.float32)
    w = rng.integers(-3, 4, size=filters).astype(np.float32)
    z = rng.integers(-2, 3, size=(1, 6, 4)).astype(np.float32)
    expected = np.zeros_like(z)
    transposed = np.zeros_like(x)
    for channel in range(6):
        group = slice(2 * (channel // 3), 2 * (channel // 3) + 2)
        for t in range(4):
            for tap in range(3):
                pos = t * 2 + tap * 2 - 1
                if 0 <= pos < 9:
                    expected[0, channel, t] += x[0, group, pos] @ w[channel, :, tap]
                    transposed[0, group, pos] += z[0, channel, t] * w[channel, :, tap]
    np.testing.assert_array_equal(forward.run(x=x, w=w)["y"], expected)
    np.testing.assert_array_equal(backward.run(x=z, w=w)["y"], transposed)


@pytest.mark.parametrize("op", ["Conv", "ConvTranspose"])
@pytest.mark.parametrize("mode", ["SAME_UPPER", "SAME_LOWER"])
def test_original_same_padding_requires_unit_strides(
    tmp_path: Path, op: str, mode: str
) -> None:
    model = _model(op, 6, (1, 1, 5), (1, 1, 2), auto_pad=mode)
    x = np.arange(5, dtype=np.float32)
    w = np.array([3, -1], dtype=np.float32)
    begin = int(mode == "SAME_LOWER")
    if op == "Conv":
        expected = np.correlate(np.pad(x, (begin, 1 - begin)), w)
    else:
        expected = np.convolve(x, w)[begin : begin + 5]
    result = compile_onnx(model, tmp_path / "valid").load()
    y = result.run(x=x[None, None, :], w=w[None, None, :])["y"]
    np.testing.assert_array_equal(y[0, 0], expected)
    model.graph.node[0].attribute.append(helper.make_attribute("strides", [2]))
    with pytest.raises(CompileError, match="auto_pad"):
        compile_onnx(model, tmp_path / "ambiguous")


@pytest.mark.parametrize(
    ("op", "opset", "attrs"),
    [
        ("Conv", 6, {"unsupported": 0}),
        ("ConvTranspose", 11, {"output_padding": [2], "strides": [2]}),
        ("Conv", 11, {"pads": [-1, 1]}),
        ("ConvTranspose", 6, {"output_shape": [5]}),
        ("ConvTranspose", 21, {"output_shape": [5], "pads": [0, 1]}),
    ],
)
def test_legacy_convolution_rejects_unverified_attributes(
    tmp_path: Path, op: str, opset: int, attrs: dict[str, Any]
) -> None:
    model = _model(op, opset, (1, 1, 5), (1, 1, 2), **attrs)
    with pytest.raises(CompileError, match=next(iter(attrs))):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("op", ["Conv", "ConvTranspose"])
@pytest.mark.parametrize("mode", ["SAME_UPPER", "SAME_LOWER"])
def test_revision_11_same_padding_tracks_the_stride(
    tmp_path: Path, op: str, mode: str
) -> None:
    model = _model(op, 11, (1, 1, 5), (1, 1, 3), auto_pad=mode, strides=[2])
    x = np.arange(5, dtype=np.float64)
    w = np.array([3, -1, 2], dtype=np.float64)
    for value in (*model.graph.input, *model.graph.output):
        value.type.tensor_type.elem_type = TensorProto.DOUBLE
    result = compile_onnx(model, tmp_path).load()
    y = result.run(x=x[None, None, :], w=w[None, None, :])["y"]
    if op == "Conv":
        expected = np.correlate(np.pad(x, (1, 1)), w)[::2]
    else:
        expanded = np.zeros(9, dtype=np.float64)
        expanded[::2] = x
        begin = int(mode == "SAME_LOWER")
        expected = np.convolve(expanded, w)[begin : begin + 10]
    np.testing.assert_array_equal(y[0, 0], expected)


@pytest.mark.parametrize("value", [[1], "invalid"])
def test_legacy_convolution_declines_duplicate_or_wrongly_typed_attributes(
    tmp_path: Path, value: str | list[int]
) -> None:
    model = _model("Conv", 6, (1, 1, 5), (1, 1, 2))
    if isinstance(value, list):
        model.graph.node[0].attribute.append(helper.make_attribute("strides", value))
    model.graph.node[0].attribute.append(helper.make_attribute("strides", value))
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("opset", [1, 6, 10])
@pytest.mark.parametrize("output_width,extra", [(8, 0), (10, 0), (11, 0), (11, 1)])
def test_original_transpose_symmetric_clip_or_extension(
    tmp_path: Path, opset: int, output_width: int, extra: int
) -> None:
    x = np.arange(1, 6, dtype=np.float32)
    w = np.array([2, -3], dtype=np.float32)
    model = _model(
        "ConvTranspose",
        opset,
        (1, 1, 5),
        (1, 1, 2),
        strides=[2],
        output_padding=[extra],
        output_shape=[output_width],
    )
    actual = (
        compile_onnx(model, tmp_path).load().run(x=x[None, None], w=w[None, None])["y"]
    )
    expanded = np.zeros(9, np.float32)
    expanded[::2] = x
    values = np.convolve(expanded, w)
    expected = (
        values[1:-1] if output_width == 8 else np.pad(values, (0, output_width - 10))
    )
    np.testing.assert_array_equal(actual, expected[None, None])


@pytest.mark.parametrize("output_shape", [[9], [12], [1, 1, 10]])
def test_original_transpose_rejects_ambiguous_clip_extension_or_rank(
    tmp_path: Path, output_shape: list[int]
) -> None:
    model = _model(
        "ConvTranspose", 8, (1, 1, 5), (1, 1, 2), strides=[2], output_shape=output_shape
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
