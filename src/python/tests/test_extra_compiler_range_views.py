from __future__ import annotations

from pathlib import Path

import pytest

from fnnx.extras.compilers.c.errors import CompileError, HarnessError

pytest.importorskip("onnx")
np = pytest.importorskip("numpy")

from fnnx.extras.compilers.c import compile_onnx  # noqa: E402
from onnx import ModelProto, TensorProto, helper  # noqa: E402


def _range() -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Split", ["bounds"], ["start", "end", "step"], num_outputs=3
                ),
                helper.make_node("Range", ["start", "end", "step"], ["y"]),
            ],
            "progression",
            [helper.make_tensor_value_info("bounds", TensorProto.INT64, [3])],
            [
                helper.make_tensor_value_info("y", TensorProto.INT64, [4]),
                helper.make_tensor_value_info("step", TensorProto.INT64, [1]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )


def test_split_operands_scalarized_only_for_range(tmp_path: Path) -> None:
    model = _range()
    compiled = compile_onnx(model, tmp_path).load()
    for start, end, step in [(1, 5, 1), (12, -4, -4), (0, 7, 2)]:
        result = compiled.run(bounds=np.array([start, end, step], dtype=np.int64))
        np.testing.assert_array_equal(result["y"], np.arange(start, end, step))
        np.testing.assert_array_equal(result["step"], [step])
    with pytest.raises(HarnessError, match="status 1"):
        compiled.run(bounds=np.array([1, 6, 1], dtype=np.int64))


def test_external_range_vector_not_scalarized(tmp_path: Path) -> None:
    model = _range()
    model.graph.input.append(
        helper.make_tensor_value_info("other", TensorProto.INT64, [1])
    )
    model.graph.node[1].input[0] = "other"
    with pytest.raises(CompileError, match="Range"):
        compile_onnx(model, tmp_path)


def test_multielement_intermediate_not_scalarized(tmp_path: Path) -> None:
    model = _range()
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 6
    model.graph.output[1].type.tensor_type.shape.dim[0].dim_value = 2
    with pytest.raises(CompileError, match="Range"):
        compile_onnx(model, tmp_path)


def test_unknown_intermediate_not_scalarized(tmp_path: Path) -> None:
    model = _range()
    model.graph.node.insert(
        1, helper.make_node("Slice", ["bounds", "start", "end"], ["unknown"])
    )
    model.graph.node[2].input[0] = "unknown"
    with pytest.raises(CompileError, match="Slice"):
        compile_onnx(model, tmp_path)
