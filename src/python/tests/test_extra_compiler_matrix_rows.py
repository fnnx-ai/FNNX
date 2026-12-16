from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import CompileError, compile_onnx


def _gemm(a: list[int | str], w: np.ndarray, *, transpose_left: int = 0) -> ModelProto:
    dtype = helper.np_dtype_to_tensor_dtype(w.dtype)
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Gemm",
                    ["x", "w", "b"],
                    ["y"],
                    transB=1,
                    transA=transpose_left,
                    alpha=0.75,
                    beta=-0.5,
                )
            ],
            "dense",
            [
                helper.make_tensor_value_info("x", dtype, a),
                helper.make_tensor_value_info("b", dtype, [w.shape[0]]),
            ],
            [helper.make_empty_tensor_value_info("y")],
            [numpy_helper.from_array(w, "w")],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("transpose_left", [0, 1])
def test_private_weight_changes_layout_once(
    tmp_path: Path, dtype: type[np.float32] | type[np.float64], transpose_left: int
) -> None:
    rng = np.random.default_rng(864)
    w: NDArray[np.float32 | np.float64] = rng.standard_normal((19, 37)).astype(dtype)
    b: NDArray[np.float32 | np.float64] = rng.standard_normal(19).astype(dtype)
    model = _gemm(
        [37, "batch"] if transpose_left else ["batch", 37],
        w,
        transpose_left=transpose_left,
    )
    original = model.SerializeToString()
    result = compile_onnx(model, tmp_path, runtime_dims={"batch": 4})
    assert model.SerializeToString() == original
    assert result.report["memory"]["weights_bytes"] == w.nbytes
    assert result.report["memory"]["arena_bytes"] == 0
    assert any(k.endswith("_rows") for k in result.report["kernels"])
    compiled = result.load()
    for rows in (4, 1, 2):
        a: NDArray[np.float32 | np.float64] = rng.standard_normal((rows, 37)).astype(
            dtype
        )
        total: NDArray[np.float32 | np.float64] = np.zeros((rows, 19), dtype=dtype)
        for k in range(37):
            total += a[:, k, None] * w[:, k]
        x = np.ascontiguousarray(a.T if transpose_left else a)
        np.testing.assert_array_equal(
            compiled.run(x=x, b=b)["y"], total * 0.75 - b * 0.5
        )


@pytest.mark.parametrize(
    "visibility", ["output", "consumer", "operand", "dynamic", "capture"]
)
def test_visible_or_runtime_matrix_keeps_original_layout(
    tmp_path: Path, visibility: str
) -> None:
    w = np.arange(1024, dtype=np.float32).reshape(32, 32) % 11
    x = np.arange(1024, dtype=np.float32).reshape(32, 32) % 7
    b: NDArray[np.float32] = np.zeros(32, dtype=np.float32)
    model = _gemm([32, 32], w)
    graph = model.graph
    inputs: dict[str, np.ndarray] = {"x": x, "b": b}
    w_info = helper.make_tensor_value_info("w", TensorProto.FLOAT, [32, 32])
    if visibility == "output":
        graph.output.append(w_info)
    elif visibility == "dynamic":
        del graph.initializer[:]
        graph.input.append(w_info)
        inputs["w"] = w
    elif visibility == "operand":
        graph.node[0].input[2] = "w"
        del graph.input[1]
        del inputs["b"]
        b = w
    else:
        graph.output.append(
            helper.make_tensor_value_info("z", TensorProto.FLOAT, [32, 32])
        )
        if visibility == "consumer":
            graph.node.append(helper.make_node("MatMul", ["x", "w"], ["z"]))
        else:
            branch = helper.make_graph(
                [helper.make_node("MatMul", ["x", "w"], ["p"])],
                "product",
                [],
                [helper.make_tensor_value_info("p", TensorProto.FLOAT, [32, 32])],
            )
            graph.node.append(
                helper.make_node(
                    "If", ["take"], ["z"], then_branch=branch, else_branch=branch
                )
            )
            graph.input.append(
                helper.make_tensor_value_info("take", TensorProto.BOOL, [])
            )
            inputs["take"] = np.asarray(True)
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["weights_bytes"] == (
        0 if visibility == "dynamic" else w.nbytes
    )
    out = result.load().run(inputs)
    np.testing.assert_array_equal(out["y"], (x @ w.T) * 0.75 - b * 0.5)
    if "w" in out:
        np.testing.assert_array_equal(out["w"], w)
    if "z" in out:
        np.testing.assert_array_equal(out["z"], x @ w)


@pytest.mark.parametrize("columns", [1, 17])
def test_broadcast_batches_and_vector_outputs(tmp_path: Path, columns: int) -> None:
    rng = np.random.default_rng(864)
    a = rng.standard_normal((3, 1, 2, 35)).astype(np.float32)
    b = rng.standard_normal((1, 4, 35, columns)).astype(np.float32)
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["a", "b"], ["y"])],
            "product",
            [
                helper.make_tensor_value_info("a", TensorProto.FLOAT, a.shape),
                helper.make_tensor_value_info("b", TensorProto.FLOAT, b.shape),
            ],
            [helper.make_empty_tensor_value_info("y")],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["arena_bytes"] == 0
    assert any(k.endswith("_rows") for k in result.report["kernels"]) == (columns > 1)
    expected = np.zeros((3, 4, 2, columns), dtype=np.float32)
    for k in range(35):
        expected += a[..., k, None] * b[..., None, k, :]
    np.testing.assert_array_equal(result.load().run(a=a, b=b)["y"], expected)


def test_mismatched_private_weight_rejected_before_packing(tmp_path: Path) -> None:
    model = _gemm([2, 35], np.ones((32, 36), dtype=np.float32))
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
