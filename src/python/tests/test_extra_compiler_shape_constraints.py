from __future__ import annotations

from pathlib import Path

import pytest

from fnnx.extras.compilers.c.errors import CompileError, HarnessError

pytest.importorskip("onnx")
np = pytest.importorskip("numpy")

from fnnx.extras.compilers.c import compile_onnx  # noqa: E402
from onnx import ModelProto, TensorProto, helper  # noqa: E402


def _pointwise(shape: list[int], bias_shape: list[int]) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Slice", ["x", "start", "end"], ["view"]),
                helper.make_node("Sin", ["view"], ["wave"]),
                helper.make_node("Mul", ["wave", "bias"], ["scaled"]),
                helper.make_node("Neg", ["view"], ["opposite"]),
                helper.make_node("Add", ["opposite", "scaled"], ["y"]),
            ],
            "pointwise",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [13]),
                helper.make_tensor_value_info("start", TensorProto.INT64, [1]),
                helper.make_tensor_value_info("end", TensorProto.INT64, [1]),
                helper.make_tensor_value_info("bias", TensorProto.FLOAT, bias_shape),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )


@pytest.mark.parametrize("size", [0, 3, 10])
def test_slice_length_constrained_through_pointwise_branches(
    tmp_path: Path, size: int
) -> None:
    compiled = compile_onnx(_pointwise([size], []), tmp_path).load()
    x = np.arange(13, dtype=np.float32)
    bias = np.array(-1.25, dtype=np.float32)
    for start in range(14 - size):
        end = start + size
        result = compiled.run(
            x=x,
            start=np.array([start], dtype=np.int64),
            end=np.array([end], dtype=np.int64),
            bias=bias,
        )
        data = x[start:end]
        np.testing.assert_allclose(result["y"], -data + np.sin(data) * bias, rtol=1e-6)
    with pytest.raises(HarnessError, match="status 1"):
        compiled.run(
            x=x,
            start=np.array([0], dtype=np.int64),
            end=np.array([size + 1], dtype=np.int64),
            bias=bias,
        )


@pytest.mark.parametrize("bias_shape", [[3], [1]])
def test_broadcast_cannot_constrain_view(tmp_path: Path, bias_shape: list[int]) -> None:
    with pytest.raises(CompileError, match="Slice"):
        compile_onnx(_pointwise([3], bias_shape), tmp_path)


def test_independent_shapes_cannot_constrain_each_other(tmp_path: Path) -> None:
    model = _pointwise([3], [])
    model.graph.node.insert(
        0, helper.make_node("Slice", ["x", "end", "start"], ["other"])
    )
    model.graph.node[-1].input[0] = "other"
    with pytest.raises(CompileError, match="Slice"):
        compile_onnx(model, tmp_path)


def test_conflicting_contracts_rejected(tmp_path: Path) -> None:
    model = _pointwise([3], [])
    model.graph.node.append(helper.make_node("Identity", ["view"], ["z"]))
    model.graph.output.append(
        helper.make_tensor_value_info("z", TensorProto.FLOAT, [4])
    )
    with pytest.raises(CompileError, match="conflicting output shapes"):
        compile_onnx(model, tmp_path)
