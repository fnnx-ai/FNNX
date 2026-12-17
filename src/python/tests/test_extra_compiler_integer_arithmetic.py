from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import NodeProto, TensorProto as T, defs, helper

from fnnx.extras.compilers.c import CompiledModel, HarnessError, compile_onnx, harness


def _compile(
    tmp_path: Path,
    nodes: list[NodeProto],
    inputs: dict[str, np.ndarray],
    outputs: Mapping[str, int],
    shape: tuple[int, ...],
    opset: int = 21,
) -> CompiledModel:
    tensor = helper.make_tensor_value_info
    graph = helper.make_graph(
        nodes,
        "products",
        [
            tensor(name, helper.np_dtype_to_tensor_dtype(value.dtype), value.shape)
            for name, value in inputs.items()
        ],
        [tensor(name, dtype, shape) for name, dtype in outputs.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    return compile_onnx(model, tmp_path).load()


@pytest.mark.parametrize("op", ["MatMul", "Conv"])
def test_integer_products_wrap_before_requantization(tmp_path: Path, op: str) -> None:
    # Each half alone can overflow int32. The last row cancels after overflow.
    half = 68_000
    x = np.full((3, 2 * half), 255, dtype=np.uint8)
    x[1] = 0
    x[2, half:] = 0
    w = np.full((2, 2 * half), 127, dtype=np.int8)
    w[0, half:] = -128
    conv = op == "Conv"
    inputs: dict[str, np.ndarray] = {
        "x": x[:, :, None, None] if conv else x,
        "w": w[:, :, None, None] if conv else w.T,
        "xz": np.array(127, np.uint8),
        "wz": np.array(-128, np.int8),
        "s": np.array(1, np.float32),
        "ys": np.array(2**25, np.float32),
        "yz": np.array(128, np.uint8),
    }
    scaled = ["x", "s", "xz", "w", "s", "wz", "ys", "yz"]
    if conv:
        inputs["bias"] = np.array([2**31 - 1, -(2**31)], np.int32)
        scaled.append("bias")
    nodes = [
        helper.make_node(op + "Integer", ["x", "w", "xz", "wz"], ["integer"]),
        helper.make_node("QLinear" + op, scaled, ["quantized"]),
    ]
    shape = (3, 2, 1, 1) if conv else (3, 2)
    model = _compile(
        tmp_path, nodes, inputs, {"integer": T.INT32, "quantized": T.UINT8}, shape
    )
    result = model.run(inputs)
    exact = (x.astype(np.int64) - 127) @ (w.astype(np.int64) + 128).T
    np.testing.assert_array_equal(
        result["integer"], exact.astype(np.int32).reshape(shape)
    )
    biased = exact + inputs["bias"] if conv else exact
    expected = np.rint(biased.astype(np.int32) / 2**25) + 128
    np.testing.assert_array_equal(
        result["quantized"], expected.astype(np.uint8).reshape(shape)
    )


def _wrapped(value: int, dtype: np.dtype) -> int:
    info = np.iinfo(dtype)
    return int((value - info.min) % (1 << info.bits) + info.min)


@pytest.mark.parametrize(
    "name", ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]
)
def test_integer_pointwise_endpoints(tmp_path: Path, name: str) -> None:
    dtype = np.dtype(name)
    info = np.iinfo(dtype)
    x = np.array([info.min, info.max, info.max - 1, 0, 7], dtype)
    y = np.array([-1 if info.min else 1, info.max, 2, 1, 3], dtype)
    inputs = {"x": x, "y": y}
    ops = ["Add", "Sub", "Mul", "Div"]
    nodes = [helper.make_node(op, ["x", "y"], [op]) for op in ops]
    if info.min:
        ops.extend(["Neg", "Abs"])
        nodes.extend(helper.make_node(op, ["x"], [op]) for op in ["Neg", "Abs"])
    outputs = dict.fromkeys(ops, helper.np_dtype_to_tensor_dtype(dtype))
    native = _compile(tmp_path, nodes, inputs, outputs, x.shape)
    actual = native.run(inputs)
    for i, (a, b) in enumerate(zip(x.tolist(), y.tolist(), strict=True)):
        division = abs(a) // abs(b) * (-1 if (a < 0) != (b < 0) else 1)
        for key, value in zip(ops, [a + b, a - b, a * b, division, -a, abs(a)]):
            assert actual[key][i].item() == _wrapped(value, dtype)
    y[-1] = 0
    with pytest.raises(HarnessError, match="status 1"):
        native.run(inputs)


def test_checked_integer_broadcast_and_mixed_power(tmp_path: Path) -> None:
    inputs = {
        "x": np.array([4, -4], np.int32),
        "y": np.array(2, np.int32),
        "e": np.array([0.5, 3.0]),
    }
    nodes = [
        helper.make_node("Div", ["x", "y"], ["q"]),
        helper.make_node("Pow", ["x", "e"], ["p"]),
        helper.make_node("Pow", ["x", "y"], ["square"]),
    ]
    outputs = dict.fromkeys(("q", "p", "square"), T.INT32)
    native = _compile(tmp_path, nodes, inputs, outputs, (2,))
    actual = native.run(inputs)
    np.testing.assert_array_equal(actual["q"], [2, -2])
    np.testing.assert_array_equal(actual["p"], [2, -64])
    np.testing.assert_array_equal(actual["square"], [16, 16])
    for bad in (
        {"y": np.array(0, np.int32)},
        *({"e": np.array([0.5, v])} for v in (0.5, 32.0, np.nan, np.inf)),
    ):
        with pytest.raises(HarnessError, match="status 1"):
            native.run({**inputs, **bad})
    np.testing.assert_array_equal(native.run(inputs)["q"], [2, -2])


@pytest.mark.parametrize("name", ["int32", "uint32", "int64", "uint64"])
def test_integer_matrix_products_keep_low_bits_and_endpoints(
    tmp_path: Path, name: str
) -> None:
    dtype = np.dtype(name)
    info = np.iinfo(dtype)
    a = np.array([[info.max, info.max - 2], [info.min, info.min + 3]], dtype)
    b = np.array([[1, 2], [0, info.max]], dtype)
    bias = np.array([info.min + 1, 7], dtype)
    nodes = [
        helper.make_node("MatMul", ["a", "b"], ["matmul"]),
        helper.make_node("Gemm", ["a", "b"], ["gemm"]),
        helper.make_node("Gemm", ["a", "b", "bias"], ["scaled"], alpha=3.0, beta=-2.0),
    ]
    outputs = dict.fromkeys(
        ("matmul", "gemm", "scaled"), helper.np_dtype_to_tensor_dtype(dtype)
    )
    inputs = {"a": a, "b": b, "bias": bias}
    native = _compile(tmp_path, nodes, inputs, outputs, (2, 2))
    actual = native.run(inputs)
    exact = a.astype(object) @ b.astype(object)
    scaled = 3 * exact - 2 * bias.astype(object)
    for result, values in (("gemm", exact), ("matmul", exact), ("scaled", scaled)):
        expected = np.array([_wrapped(v, dtype) for v in values.flat], dtype).reshape(
            2, 2
        )
        np.testing.assert_array_equal(actual[result], expected)


@pytest.mark.parametrize("alpha", [1.5, np.inf, np.nan])
def test_fractional_integer_gemm_guards_truncation(
    tmp_path: Path, alpha: float
) -> None:
    inputs = {"a": np.array([[2**31 - 1]], np.int32), "b": np.ones((1, 1), np.int32)}
    nodes = [helper.make_node("Gemm", ["a", "b"], ["out"], alpha=alpha)]
    native = _compile(tmp_path, nodes, inputs, {"out": T.INT32}, (1, 1))
    with pytest.raises(HarnessError, match="status 1"):
        native.run(inputs)
    if np.isfinite(alpha):
        inputs["a"].fill(-7)
        np.testing.assert_array_equal(native.run(inputs)["out"], [[-10]])


@pytest.mark.parametrize("name", ["int32", "int64", "uint64"])
def test_integer_reductions_preserve_element_width(tmp_path: Path, name: str) -> None:
    dtype = np.dtype(name)
    limits = np.iinfo(dtype)
    x = np.array([limits.max, 2, limits.min, 3], dtype)
    inputs = {"x": x}
    values = x.tolist()
    expected = {
        "ReduceSum": sum(values),
        "ReduceProd": math.prod(values),
        "ReduceL1": sum(map(abs, values)),
        "ReduceSumSquare": sum(v * v for v in values),
    }
    nodes = [helper.make_node(op, ["x"], [op], keepdims=0) for op in expected]
    elem_type = helper.np_dtype_to_tensor_dtype(dtype)
    model = _compile(tmp_path, nodes, inputs, dict.fromkeys(expected, elem_type), ())
    result = model.run(inputs)
    for op, value in expected.items():
        assert result[op].item() == _wrapped(value, dtype)
    axis = np.array(0, np.int64)
    running = {"CumSum": [sum(values[: i + 1]) for i in range(len(values))]}
    if defs.onnx_opset_version() >= 26:
        running["CumProd"] = [math.prod(values[: i + 1]) for i in range(len(values))]
    scan = _compile(
        tmp_path,
        [helper.make_node(op, ["x", "axis"], [op]) for op in running],
        {**inputs, "axis": axis},
        dict.fromkeys(running, elem_type),
        x.shape,
        opset=min(26, defs.onnx_opset_version()),
    )
    result = scan.run(x=x, axis=axis)
    for op, totals in running.items():
        expected_scan = np.array([_wrapped(v, dtype) for v in totals], dtype)
        np.testing.assert_array_equal(result[op], expected_scan)


@pytest.mark.parametrize("name", ["int64", "uint64"])
def test_integer_singleton_mean_preserves_extrema(tmp_path: Path, name: str) -> None:
    dtype = np.dtype(name)
    x = np.array([np.iinfo(dtype).max], dtype)
    node = helper.make_node("ReduceMean", ["x"], ["y"])
    native = _compile(
        tmp_path,
        [node],
        {"x": x},
        {"y": helper.np_dtype_to_tensor_dtype(dtype)},
        x.shape,
    )
    np.testing.assert_array_equal(native.run(x=x)["y"], x)
    x -= 30
    np.testing.assert_array_equal(native.run(x=x)["y"], x)


@pytest.mark.parametrize("op", ["ReduceL2", "ReduceLogSum", "ReduceLogSumExp"])
@pytest.mark.parametrize("runtime_axis", [False, True])
def test_integer_reductions_guard_invalid_results(
    tmp_path: Path, op: str, runtime_axis: bool
) -> None:
    maximum = 2**31 - 1
    bad, good, expected = {
        "ReduceL2": ([50000, 0, 0], [3, 0, 4], 5),
        "ReduceLogSum": ([maximum, 1, 0], [4, 3, 1], 2),
        "ReduceLogSumExp": ([maximum] * 3, [-3] * 3, -1),
    }[op]
    x = np.array(bad, np.int32)
    inputs: dict[str, np.ndarray] = {"x": x}
    if runtime_axis:
        inputs["axes"] = np.array([0], np.int64)
    node = helper.make_node(op, list(inputs), ["out"])
    compiled = _compile(tmp_path, [node], inputs, {"out": T.INT32}, (1,))
    with pytest.raises(HarnessError, match="status 1"):
        compiled.run(inputs)
    x[:] = good
    np.testing.assert_array_equal(compiled.run(inputs)["out"], [expected])
    if op == "ReduceLogSum":
        x[:] = 0
        with pytest.raises(HarnessError, match="status 1"):
            compiled.run(inputs)


@pytest.mark.parametrize("name", ["int32", "uint32", "int64", "uint64"])
def test_integer_log_sum_exp_uses_the_full_width_difference(
    tmp_path: Path, name: str
) -> None:
    dtype = np.dtype(name)
    limits = np.iinfo(dtype)
    x = np.array([limits.min, limits.max, limits.max - 1], dtype)
    inputs = {"x": x}
    node = helper.make_node("ReduceLogSumExp", ["x"], ["out"])
    kind = helper.np_dtype_to_tensor_dtype(dtype)
    compiled = _compile(tmp_path, [node], inputs, {"out": kind}, (1,))
    np.testing.assert_array_equal(
        compiled.run(inputs)["out"], np.array([limits.max], dtype)
    )
    x[:] = limits.max
    with pytest.raises(HarnessError, match="status 1"):
        compiled.run(inputs)


@pytest.mark.parametrize(("opset", "expected"), [(13, 8192), (18, 8193)])
def test_integer_euclidean_norm_respects_sqrt_precision(
    tmp_path: Path, opset: int, expected: int
) -> None:
    # The sum of squares is 8193² - 1. ReduceL2-18 takes the root in float32.
    inputs = {"x": np.array([8192, 128], np.int32)}
    node = helper.make_node("ReduceL2", ["x"], ["out"])
    compiled = _compile(tmp_path, [node], inputs, {"out": T.INT32}, (1,), opset)
    np.testing.assert_array_equal(compiled.run(inputs)["out"], [expected])


@pytest.mark.parametrize("op", ["ReduceLogSum", "ReduceLogSumExp"])
def test_integer_empty_logarithmic_group_is_undefined(tmp_path: Path, op: str) -> None:
    inputs = {"x": np.empty(0, np.uint32)}
    node = helper.make_node(op, ["x"], ["out"])
    compiled = _compile(tmp_path, [node], inputs, {"out": T.UINT32}, (1,))
    with pytest.raises(HarnessError, match="status 1"):
        compiled.run(inputs)


_SANITIZE = "-fsanitize=undefined,float-cast-overflow"


def test_integer_kernels_under_ubsan(tmp_path: Path) -> None:
    if not shutil.which("gcc"):
        pytest.skip("requires GCC with UBSan")
    probe = subprocess.run(
        ["gcc", _SANITIZE, "-x", "c", "-", "-o", str(tmp_path / "probe")],
        input=b"int main(void) { return 0; }\n",
        capture_output=True,
    )
    if probe.returncode:
        pytest.skip("GCC sanitizer runtime unavailable")
    # Keep a failing native arithmetic operation isolated from the test process.
    process = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "CC": "gcc"},
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr


if __name__ == "__main__":
    flags = (
        *harness.STRICT_FLAGS,
        _SANITIZE,
        "-fno-sanitize-recover=all",
        "-O2",
        "-pedantic-errors",
    )
    directory = Path(sys.argv[1])
    with patch.object(harness, "STRICT_FLAGS", flags):
        for kind in ("MatMul", "Conv"):
            test_integer_products_wrap_before_requantization(directory, kind)
        for dtype_name in ("int32", "int64", "uint16"):
            test_integer_pointwise_endpoints(directory, dtype_name)
        test_checked_integer_broadcast_and_mixed_power(directory)
        for dtype_name in ("int32", "uint32", "int64", "uint64"):
            test_integer_matrix_products_keep_low_bits_and_endpoints(
                directory, dtype_name
            )
        test_fractional_integer_gemm_guards_truncation(directory, 1.5)
        for dtype_name in ("int32", "int64", "uint64"):
            test_integer_reductions_preserve_element_width(directory, dtype_name)
        for dtype_name in ("int64", "uint64"):
            test_integer_singleton_mean_preserves_extrema(directory, dtype_name)
        for op in ("ReduceL2", "ReduceLogSum", "ReduceLogSumExp"):
            test_integer_reductions_guard_invalid_results(directory, op, True)
        for dtype_name in ("int32", "uint32", "int64", "uint64"):
            test_integer_log_sum_exp_uses_the_full_width_difference(
                directory, dtype_name
            )
