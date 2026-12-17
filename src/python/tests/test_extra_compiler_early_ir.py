"""Old IR imports, shape propagation and the pre-opset-7 inference contract."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper

from fnnx.extras.compilers.c import CompileError, compile_onnx
from fnnx.extras.compilers.c.onnx.loader import load_model


def _pipeline(opset: int) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Relu", ["x"], ["hidden"], consumed_inputs=[1]),
                helper.make_node("Dropout", ["hidden"], ["dropped", "mask"], is_test=1),
                helper.make_node("Cast", ["dropped"], ["y"], to="INT32"),
            ],
            "legacy",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
            [
                helper.make_tensor_value_info("y", TensorProto.INT32, None),
                helper.make_tensor_value_info("mask", TensorProto.FLOAT, None),
            ],
        ),
        opset_imports=[helper.make_opsetid("", opset)],
    )


@pytest.mark.parametrize("ir", [1, 2])
def test_implicit_first_opset(tmp_path: Path, ir: int) -> None:
    model = _pipeline(1)
    model.ir_version = ir
    del model.opset_import[:]
    assert load_model(model).opsets == {"": 1}
    x = np.array([[-3.0, 0.0], [1.75, 4.5]], dtype=np.float32)
    original = x.copy()
    result = compile_onnx(model, tmp_path).load().run({"x": x})
    np.testing.assert_array_equal(result["y"], [[0, 0], [1, 4]])
    np.testing.assert_array_equal(result["mask"], np.ones_like(x))
    np.testing.assert_array_equal(x, original)
    assert not model.opset_import
    assert model.graph.node[0].attribute[0].name == "consumed_inputs"


@pytest.mark.parametrize("ir", [0, 3, 10])
def test_no_implicit_opset_after_ir_two(ir: int) -> None:
    model = _pipeline(1)
    model.ir_version = ir
    del model.opset_import[:]
    with pytest.raises(CompileError, match="imports no opset"):
        load_model(model)


@pytest.mark.parametrize("flags", [[-1], [2], [1, 0], 1])
def test_invalid_consumed_inputs(flags: list[int] | int) -> None:
    model = _pipeline(1)
    model.graph.node[0].attribute[0].CopyFrom(
        helper.make_attribute("consumed_inputs", flags)
    )
    with pytest.raises(CompileError, match="consumed_inputs"):
        load_model(model)


@pytest.mark.parametrize("target", ["STRING", "NO_TYPE", TensorProto.INT32])
def test_legacy_cast_requires_numeric_type_name(
    tmp_path: Path, target: str | int
) -> None:
    model = _pipeline(5)
    model.graph.node[2].attribute[0].CopyFrom(helper.make_attribute("to", target))
    with pytest.raises(CompileError, match="Cast"):
        compile_onnx(model, tmp_path)


def test_legacy_cast_checks_declared_result(tmp_path: Path) -> None:
    model = _pipeline(1)
    model.graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT
    with pytest.raises(CompileError, match="Cast"):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("opset", [1, 6])
@pytest.mark.parametrize("mode", [None, 0, 2])
def test_legacy_dropout_requires_explicit_inference(
    tmp_path: Path, opset: int, mode: int | None
) -> None:
    model = _pipeline(opset)
    node = model.graph.node[1]
    node.input[0] = "x"
    del node.attribute[:]
    if mode is not None:
        node.attribute.append(helper.make_attribute("is_test", mode))
    node.output[0] = "y"
    del model.graph.node[2]
    del model.graph.node[0]
    model.graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT
    with pytest.raises(CompileError, match="is_test"):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("extra_input", [False, True])
def test_initial_schema_catches_invalid_signatures(extra_input: bool) -> None:
    model = _pipeline(1)
    if extra_input:
        model.graph.node[0].input.append("x")
    else:
        model.graph.node[0].attribute.append(helper.make_attribute("alpha", 1.0))
    with pytest.raises(CompileError, match="Relu"):
        load_model(model)
