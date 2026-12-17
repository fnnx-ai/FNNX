from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, defs, helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError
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


def _training(version: int, mask: bool) -> ModelProto:
    model = _model(version)
    model.graph.node[0].input.extend(["ratio", "training"])
    model.graph.input.extend(
        [
            helper.make_tensor_value_info("ratio", TensorProto.DOUBLE, []),
            helper.make_tensor_value_info("training", TensorProto.BOOL, []),
        ]
    )
    if mask:
        model.graph.output.append(
            helper.make_tensor_value_info("mask", TensorProto.BOOL, [3, 5])
        )
    return model


@pytest.mark.parametrize(
    "version", [v for v in [12, 13, 22] if v <= defs.onnx_opset_version()]
)
@pytest.mark.parametrize("mask", [True, False])
def test_dynamic_dropout_accepts_only_deterministic_calls(
    tmp_path: Path, version: int, mask: bool
) -> None:
    compiled = compile_onnx(_training(version, mask), tmp_path).load()
    x = np.arange(15, dtype=np.float32).reshape(3, 5) - 7
    for ratio in (-0.5, 0.01, 0.9, 1.0, 1.25, np.nan, np.inf):
        with pytest.raises(HarnessError, match="status 1"):
            compiled.run(x=x, ratio=np.array(ratio), training=np.array(True))
    for mode, ratio in ((False, 0.5), (True, 0.0), (False, 0.99), (True, -0.0)):
        outputs = compiled.run(x=x, ratio=np.array(ratio), training=np.array(mode))
        np.testing.assert_array_equal(outputs["y"], x)
        if mask:
            np.testing.assert_array_equal(
                outputs["mask"], np.ones(x.shape, dtype=np.bool_)
            )


@pytest.mark.parametrize("ratio", [0.0, 0.25])
def test_fixed_training_dropout_requires_zero_ratio(
    tmp_path: Path, ratio: float
) -> None:
    model = _training(13, True)
    model.graph.initializer.extend(
        [
            helper.make_tensor("ratio", TensorProto.DOUBLE, [], [ratio]),
            helper.make_tensor("training", TensorProto.BOOL, [], [1]),
        ]
    )
    if ratio:
        with pytest.raises(CompileError, match="inference mode"):
            compile_onnx(model, tmp_path)
        return
    x = np.full((3, 5), -4.5, dtype=np.float32)
    outputs = compile_onnx(model, tmp_path).load().run(x=x)
    np.testing.assert_array_equal(outputs["y"], x)
    np.testing.assert_array_equal(outputs["mask"], np.ones(x.shape, dtype=np.bool_))


@pytest.mark.parametrize("index", [1, 2])
def test_dropout_rejects_vector_flags(tmp_path: Path, index: int) -> None:
    model = _training(min(22, defs.onnx_opset_version()), True)
    model.graph.input[index].type.tensor_type.shape.dim.add(dim_value=2)
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
