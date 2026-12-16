from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import NodeProto, TensorProto as T, helper

from fnnx.extras.compilers.c import CompiledModel, compile_onnx, harness


def _compile(
    tmp_path: Path,
    nodes: list[NodeProto],
    inputs: dict[str, np.ndarray],
    outputs: dict[str, int],
    shape: tuple[int, ...],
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
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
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
    inputs = {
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
