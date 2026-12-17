"""Small independent oracles for imports that predate usable runtime kernels."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

pytest.importorskip("onnx")

import test_extra_compiler_legacy_recurrent as recurrent
from onnx import ValueInfoProto, helper

from fnnx.extras.compilers.c import compile_onnx


_Attrs = dict[str, int | float | list[int] | list[float]]


class _Case(NamedTuple):
    inputs: tuple[np.ndarray, ...]
    outputs: tuple[np.ndarray, ...]
    attrs: _Attrs


_BINARY = {
    "Add": np.add,
    "Sub": np.subtract,
    "Div": np.divide,
    "Mul": np.multiply,
    "Pow": np.power,
    "And": np.logical_and,
    "Or": np.logical_or,
    "Xor": np.logical_xor,
    "Equal": np.equal,
    "Greater": np.greater,
    "Less": np.less,
}


def _binary(name: str, x: np.ndarray) -> _Case:
    y: np.ndarray = np.array([2, 3], np.float32)
    if name in {"And", "Or", "Xor", "Equal"}:
        x, y = x > 0, y > 2
    # The trailing axis has a different length. Modern broadcasting would fail.
    expected = _BINARY[name](x, y[:, None])
    return _Case((x, y), (expected,), {"broadcast": 1, "axis": 0})


def _normalization(name: str, opset: int, x: np.ndarray) -> _Case:
    data = np.stack((x, x + 2))[:, :, None, :]
    scale = np.array([0.25, 1.5], np.float32)
    bias = np.array([-1, 2], np.float32)
    inputs: tuple[np.ndarray, ...] = (data, scale, bias)
    attrs: _Attrs = {"epsilon": 0.25}
    if name == "BatchNormalization":
        attrs["is_test"] = 1
        if opset < 6:
            attrs["consumed_inputs"] = [0, 0, 0, 1, 1]
        mean = np.array([0, 3], np.float32)
        variance = np.array([1, 4], np.float32)
        inputs += (mean, variance)
        mean, variance = mean[:, None, None], variance[:, None, None]
    else:
        mean = data.mean(axis=(2, 3), keepdims=True)
        variance = data.var(axis=(2, 3), keepdims=True)
    normalized = (data - mean) / np.sqrt(variance + 0.25)
    expected = normalized * scale[:, None, None] + bias[:, None, None]
    return _Case(inputs, (expected,), attrs)


def _pool(name: str) -> _Case:
    data = np.array([[[1, -2, 3, 4]]], np.float32)
    if name == "AveragePool":
        expected = np.array([[[-0.5, 2 / 3, 5 / 3, 3.5]]], np.float32)
        return _Case((data,), (expected,), {"kernel_shape": [3], "pads": [1, 1]})
    width = 4 if name == "GlobalLpPool" else 3
    windows = np.lib.stride_tricks.sliding_window_view(data, width, axis=-1)
    expected = np.linalg.norm(windows, ord=1.5, axis=-1)
    attrs: _Attrs = {"p": 1.5}
    if name == "LpPool":
        attrs["kernel_shape"] = [width]
    return _Case((data,), (expected,), attrs)


def _elementwise(name: str, x: np.ndarray) -> _Case | None:
    if name == "Clip":
        return _Case((x,), (np.clip(x, -0.75, 1.5),), {"min": -0.75, "max": 1.5})
    if name in {"Sum", "Mean", "Max", "Min"}:
        values = (x, x[:, ::-1].copy(), -x)
        stacked = np.stack(values)
        expected = {
            "Sum": stacked.sum(axis=0),
            "Mean": stacked.mean(axis=0),
            "Max": stacked.max(axis=0),
            "Min": stacked.min(axis=0),
        }
        return _Case(values, (expected[name],), {})
    if name in {"Log", "Reciprocal", "Sqrt"}:
        x = x + 4
    unary = {
        "Abs": np.abs,
        "Ceil": np.ceil,
        "Exp": np.exp,
        "Floor": np.floor,
        "Log": np.log,
        "Neg": np.negative,
        "Reciprocal": np.reciprocal,
        "Sqrt": np.sqrt,
        "Tanh": np.tanh,
    }
    if name in unary:
        return _Case((x,), (unary[name](x),), {})
    activations = {
        "Relu": np.maximum(x, 0),
        "LeakyRelu": np.where(x < 0, x * 0.01, x),
        "Sigmoid": 1 / (1 + np.exp(-x)),
        "HardSigmoid": np.clip(0.2 * x + 0.5, 0, 1),
        "Elu": np.where(x < 0, np.expm1(x), x),
        "Selu": 1.0507 * np.where(x < 0, 1.6732 * np.expm1(x), x),
    }
    if name in activations:
        return _Case((x,), (activations[name],), {})
    return None


def _view(name: str, opset: int, x: np.ndarray) -> _Case | None:
    if name == "Pad" and opset == 1:
        expected = np.pad(x, ((1, 0), (0, 2)), constant_values=2.5)
        return _Case((x,), (expected,), {"paddings": [1, 0, 0, 2], "value": 2.5})
    if name == "Upsample" and opset < 9:
        data = x[None, None]
        expected = data.repeat(2, axis=2).repeat(3, axis=3)
        attrs: _Attrs = (
            {"height_scale": 2.0, "width_scale": 3.0}
            if opset < 7
            else {"scales": [1.0, 1.0, 2.0, 3.0]}
        )
        return _Case((data,), (expected,), attrs)
    if name == "Split" and opset == 1:
        return _Case((x,), (x[:, :1], x[:, 1:]), {"axis": 1, "split": [1, 2]})
    if name == "Concat" and opset < 4:
        y = x[:, :1].copy()
        return _Case((x, y), (np.concatenate((x, y), axis=1),), {})
    if name == "Reshape" and opset < 5:
        return _Case((x,), (x.reshape(3, 2),), {"shape": [3, -1]})
    if name == "Tile" and opset < 6:
        return _Case(
            (x, np.array([2], np.float32), np.array([1], np.float32)),
            (np.tile(x, (1, 2)),),
            {},
        )
    return None


def _case(name: str, opset: int) -> _Case | None:
    x = np.array([[-3, -0.5, 2], [-1, 0, 4]], np.float32)
    if name in _BINARY:
        return _binary(name, x)
    if name == "Gemm":
        w = np.array([[1, 0, -2], [3, 4, 1]], np.float32)
        b = np.array([1, 2], np.float32)
        expected = 0.5 * (x @ w.T) + 2 * b
        return _Case(
            (x, w, b),
            (expected,),
            {"transB": 1, "broadcast": 1, "alpha": 0.5, "beta": 2.0},
        )
    if name == "AveragePool" or (opset == 1 and name in {"LpPool", "GlobalLpPool"}):
        return _pool(name)
    if name == "BatchNormalization" or (name == "InstanceNormalization" and opset < 6):
        return _normalization(name, opset, x)
    if name == "Dropout":
        return _Case((x,), (x, np.ones_like(x)), {"is_test": 1, "ratio": 0.25})
    if name == "PRelu":
        slope = np.array([0.5, 0.25], np.float32)
        data = x[None, :, :]
        expected = np.where(data < 0, data * slope[:, None], data)
        return _Case((data, slope if opset < 7 else slope[:, None]), (expected,), {})
    if opset < 6:
        pointwise = _elementwise(name, x)
        if pointwise is not None:
            return pointwise
    return _view(name, opset, x)


def check_early(name: str, opset: int, tmp_path: Path) -> bool:
    if not 1 <= opset < 16 or (opset >= 7 and name not in {"PRelu", "Upsample"}):
        return False
    if name in {"GRU", "RNN", "LSTM"}:
        feeds = recurrent._inputs(name, 1)
        model = recurrent._model(name, opset, feeds, output_sequence=1)
        expected = recurrent._expected(name, opset, feeds, "forward", False)
    else:
        case = _case(name, opset)
        if case is None:
            return False
        feeds = {f"x{i}": value for i, value in enumerate(case.inputs)}
        expected = {f"y{i}": value for i, value in enumerate(case.outputs)}
        node = helper.make_node(name, list(feeds), list(expected))
        node.attribute.extend(
            helper.make_attribute(k, v) for k, v in case.attrs.items()
        )
        graph = helper.make_graph([node], name, _tensors(feeds), _tensors(expected))
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    actual = compile_onnx(model, tmp_path).load().run(feeds)
    for output, value in expected.items():
        assert actual[output].dtype == value.dtype
        assert actual[output].shape == value.shape
        tolerance = 1e-12 if value.dtype == np.float64 else 1e-6
        np.testing.assert_allclose(
            actual[output], value, atol=tolerance, rtol=tolerance
        )
    return True


def _tensors(arrays: dict[str, np.ndarray]) -> list[ValueInfoProto]:
    return [
        helper.make_tensor_value_info(
            name, helper.np_dtype_to_tensor_dtype(value.dtype), value.shape
        )
        for name, value in arrays.items()
    ]
