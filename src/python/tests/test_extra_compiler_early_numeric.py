"""Numerical coverage of the early numerical schemas."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import helper

from fnnx.extras.compilers.c import CompileError, compile_onnx


def _run(
    path: Path,
    op: str,
    version: int,
    inputs: list[np.ndarray],
    **attrs: int | str,
) -> np.ndarray:
    feeds = {f"x{i}": value for i, value in enumerate(inputs)}
    node = helper.make_node(op, list(feeds), ["y"])
    node.attribute.extend(helper.make_attribute(k, v) for k, v in attrs.items())
    graph = helper.make_graph(
        [node],
        op,
        [
            helper.make_tensor_value_info(
                name, helper.np_dtype_to_tensor_dtype(value.dtype), value.shape
            )
            for name, value in feeds.items()
        ],
        [helper.make_empty_tensor_value_info("y")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", version)])
    return compile_onnx(model, path).load().run(feeds)["y"]


@pytest.mark.parametrize("version", [10, 12, 13, 18])
def test_old_integer_product(tmp_path: Path, version: int) -> None:
    a = np.array([[2, 4], [6, 8]], dtype=np.uint8)
    b = np.array([[5, -2], [3, 10]], dtype=np.int8)
    inputs: list[np.ndarray] = [
        a,
        np.array(0.5, np.float32),
        np.array(1, np.uint8),
        b,
        np.array(0.25, np.float32),
        np.array(-1, np.int8),
        np.array(0.5, np.float32),
        np.array(3, np.uint8),
    ]
    expected = np.rint(((a.astype(int) - 1) @ (b.astype(int) + 1)) / 4) + 3
    np.testing.assert_array_equal(
        _run(tmp_path, "QLinearMatMul", version, inputs), expected
    )


@pytest.mark.parametrize("op", ["QuantizeLinear", "DequantizeLinear"])
@pytest.mark.parametrize("version", [10, 13, 18])
def test_linear_quantization(tmp_path: Path, version: int, op: str) -> None:
    x = np.array([[0, -0.75, 4], [12, -1.25, 50]], dtype=np.float32)
    scale = np.array(0.5 if version == 10 else [0.5, 0.25, 1], np.float32)
    zero = np.full(scale.shape, 7, np.uint8)
    grid = (np.rint(x / scale) + zero).astype(np.uint8)
    quantizing = op == "QuantizeLinear"
    actual = _run(tmp_path, op, version, [x if quantizing else grid, scale, zero])
    expected = grid if quantizing else (grid.astype(np.float32) - zero) * scale
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("op", ["QuantizeLinear", "DequantizeLinear"])
def test_first_revision_rejects_vector_quantization(tmp_path: Path, op: str) -> None:
    x = np.ones((2, 3), np.float32 if op == "QuantizeLinear" else np.uint8)
    with pytest.raises(CompileError):
        _run(tmp_path, op, 10, [x, np.ones(3, np.float32), np.zeros(3, np.uint8)])


@pytest.mark.parametrize("op", ["ScatterElements", "ScatterND"])
@pytest.mark.parametrize("version", [11, 13, 16])
def test_legacy_scatter(tmp_path: Path, op: str, version: int) -> None:
    x = np.array([3, -2, 4], np.float32)
    indices = np.array([-1, 0], np.int64)
    updates = np.array([11, 20], np.float32)
    inputs: list[np.ndarray] = [
        x,
        indices if op == "ScatterElements" else indices[:, None],
        updates,
    ]
    if version < 16:
        result = _run(tmp_path, op, version, inputs)
        np.testing.assert_array_equal(result, [20, -2, 11])
    else:
        result = _run(tmp_path, op, version, inputs, reduction="add")
        np.testing.assert_array_equal(result, [23, -2, 15])
    with pytest.raises(CompileError):
        _run(
            tmp_path / "invalid",
            op,
            version,
            inputs,
            reduction="max" if version == 16 else "none",
        )


def test_first_softmax_cross_entropy(tmp_path: Path) -> None:
    scores = np.array([[0, 0], [1, 2]], dtype=np.float32)
    labels = np.array([1, 0], dtype=np.int64)
    actual = _run(
        tmp_path, "SoftmaxCrossEntropyLoss", 12, [scores, labels], reduction="none"
    )
    np.testing.assert_allclose(actual, np.log([2, 1 + np.e]), rtol=1e-6)


def test_determinants_before_bfloat16(tmp_path: Path) -> None:
    x = np.array([[[0, 3], [2, 4]], [[1, 1], [2, 2]]], dtype=np.float64)
    np.testing.assert_array_equal(_run(tmp_path, "Det", 11, [x]), [-6, 0])


def check_group_scale_layout(tmp_path: Path, version: int) -> None:
    x = np.arange(48, dtype=np.float32).reshape(2, 4, 6)
    count = 2 if version < 21 else 4
    scale = np.arange(1, count + 1, dtype=np.float32)
    bias = -0.5 * scale
    y = _run(tmp_path, "GroupNormalization", version, [x, scale, bias], num_groups=2)
    grouped = x.reshape(2, 2, -1)
    centered = grouped - grouped.mean(axis=-1, keepdims=True)
    normalized = centered / np.sqrt(grouped.var(axis=-1, keepdims=True) + 1e-5)
    expected = normalized.reshape(2, count, -1) * scale[:, None] + bias[:, None]
    np.testing.assert_allclose(y, expected.reshape(x.shape), atol=1e-6)


@pytest.mark.parametrize("version,count", [(18, 4), (20, 4), (21, 2)])
def test_wrong_group_parameters(tmp_path: Path, version: int, count: int) -> None:
    x = np.arange(24, dtype=np.float32).reshape(1, 4, 6)
    scale = np.ones(count, dtype=np.float32)
    with pytest.raises(CompileError, match="shape"):
        _run(tmp_path, "GroupNormalization", version, [x, scale, scale], num_groups=2)
