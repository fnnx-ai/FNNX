from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.frontend import prepare_model
from fnnx.extras.compilers.c.onnx.loader import load_model


def _model(version: int) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("Dropout", ["x"], ["y", "mask"])],
            "drop",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, 5])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [3, 5])],
        ),
        opset_imports=[helper.make_opsetid("", version)],
    )


def test_discard_unused_unshaped_mask(tmp_path: Path) -> None:
    model = _model(9)
    prepared = prepare_model(load_model(model))
    assert list(prepared.model.graph.node[0].output) == ["y"]
    data = np.arange(15, dtype=np.float32).reshape(3, 5)
    result = compile_onnx(model, tmp_path).load().run({"x": data})
    np.testing.assert_array_equal(result["y"], data)


@pytest.mark.parametrize("version", [7, 9, 10, 13])
def test_consumed_mask_has_the_schema_type(tmp_path: Path, version: int) -> None:
    model = _model(version)
    model.graph.node.append(helper.make_node("Identity", ["mask"], ["z"]))
    dtype = TensorProto.FLOAT if version < 10 else TensorProto.BOOL
    model.graph.output.append(helper.make_tensor_value_info("z", dtype, None))
    data = np.arange(15, dtype=np.float32).reshape(3, 5)
    result = compile_onnx(model, tmp_path).load().run({"x": data})
    assert result["z"].dtype == (np.float32 if version < 10 else np.bool_)
    np.testing.assert_array_equal(result["z"], np.ones(data.shape))


def test_wrong_mask_extent_fails(tmp_path: Path) -> None:
    model = _model(9)
    model.graph.output.append(
        helper.make_tensor_value_info("mask", TensorProto.FLOAT, [15])
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
