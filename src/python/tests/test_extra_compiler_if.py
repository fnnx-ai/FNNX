from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, checker, defs, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError
from fnnx.extras.compilers.c.onnx.frontend import prepare_model
from fnnx.extras.compilers.c.onnx.loader import load_model


def _conditional() -> ModelProto:
    tensor = helper.make_tensor_value_info
    indices = tensor("indices", TensorProto.INT64, [2])
    x = tensor("x", TensorProto.FLOAT, [2])
    choose = tensor("choose", TensorProto.BOOL, [])
    outputs = [tensor(name, TensorProto.FLOAT, [2]) for name in ("result", "next")]
    bodies = {}
    for branch, op, other in (
        ("then_branch", "Gather", "indices"),
        ("else_branch", "Sub", "offset"),
    ):
        bodies[branch] = helper.make_graph(
            [
                helper.make_node(op, ["base", other], ["local"]),
                helper.make_node("Add", ["local", "offset"], ["increment"]),
            ],
            branch,
            [],
            [tensor(name, TensorProto.FLOAT, [2]) for name in ("local", "increment")],
        )
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Neg", ["x"], ["base"]),
                helper.make_node("If", ["choose"], ["y", "next"], **bodies),
                helper.make_node("Add", ["y", "base"], ["result"]),
            ],
            "conditional",
            [x, indices, choose],
            outputs,
            [numpy_helper.from_array(np.array([1, 2], dtype=np.float32), "offset")],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


@pytest.mark.parametrize("opset", range(1, defs.onnx_opset_version() + 1))
def test_if_executes_only_the_selected_branch(tmp_path: Path, opset: int) -> None:
    model = _conditional()
    model.opset_import[0].version = opset
    checker.check_model(model, full_check=True)
    native = compile_onnx(model, tmp_path).load()
    inputs = {
        "choose": np.array(False),
        "indices": np.array([3, -9], dtype=np.int64),
        "x": np.array([5, 6], dtype=np.float32),
    }
    result = native.run(inputs)
    np.testing.assert_array_equal(result["result"], [-11, -14])
    np.testing.assert_array_equal(result["next"], [-5, -6])
    with pytest.raises(HarnessError, match="status 1"):
        native.run({**inputs, "choose": np.array(True)})
    result = native.run(
        {**inputs, "choose": np.array(True), "indices": np.array([1, 0], np.int64)}
    )
    np.testing.assert_array_equal(result["result"], [-11, -11])
    np.testing.assert_array_equal(result["next"], [-5, -3])
    np.testing.assert_array_equal(native.run(inputs)["next"], [-5, -6])


@pytest.mark.parametrize(
    "dtype,shape", [(TensorProto.FLOAT, []), (TensorProto.BOOL, [2])]
)
def test_if_rejects_an_invalid_condition(
    tmp_path: Path, dtype: int, shape: list[int]
) -> None:
    model = _conditional()
    model.graph.input[-1].CopyFrom(
        helper.make_tensor_value_info("choose", dtype, shape)
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("opset", [1, 18])
def test_if_rejects_an_unavailable_outer_capture(tmp_path: Path, opset: int) -> None:
    model = _conditional()
    model.opset_import[0].version = opset
    del model.graph.initializer[:]
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_if_rejects_mismatched_branch_results(tmp_path: Path) -> None:
    model = _conditional()
    del model.graph.node[1].attribute[0].g.output[1:]
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_legacy_if_resolves_only_imported_branch_domains(tmp_path: Path) -> None:
    model = _conditional()
    model.opset_import[0].version = 1
    body = next(a.g for a in model.graph.node[1].attribute if a.name == "else_branch")
    body.node[0].CopyFrom(
        helper.make_node(
            "LabelEncoder",
            ["base"],
            ["local"],
            domain="ai.onnx.ml",
            keys_floats=[-5.0, -6.0],
            values_floats=[10.0, 20.0],
        )
    )
    with pytest.raises(CompileError, match="ai.onnx.ml"):
        load_model(model)
    model.opset_import.add(domain="ai.onnx.ml", version=4)
    checker.check_model(model, full_check=True)
    native = compile_onnx(model, tmp_path).load()
    actual = native.run(
        choose=np.array(False),
        x=np.array([5, 6], np.float32),
        indices=np.array([1, 0], np.int64),
    )
    np.testing.assert_array_equal(actual["result"], [5, 14])
    np.testing.assert_array_equal(actual["next"], [11, 22])


def test_legacy_if_checks_nested_attributes_before_stripping_hints() -> None:
    model = _conditional()
    model.opset_import[0].version = 1
    body = model.graph.node[1].attribute[0].g
    add = body.node[1]
    add.attribute.append(helper.make_attribute("consumed_inputs", [0, 1]))
    loaded = load_model(model)
    assert not loaded.model.graph.node[1].attribute[0].g.node[1].attribute
    add.attribute[0].ints[0] = 2
    with pytest.raises(CompileError, match="consumed_inputs"):
        load_model(model)
    add.attribute[0].CopyFrom(helper.make_attribute("unsupported", 1))
    with pytest.raises(CompileError, match="unsupported"):
        load_model(model)


def test_initial_if_can_infer_outer_output_types(tmp_path: Path) -> None:
    model = _conditional()
    model.opset_import[0].version = 1
    for output in model.graph.output:
        output.ClearField("type")
    native = compile_onnx(model, tmp_path).load()
    actual = native.run(
        choose=np.array(True),
        x=np.array([5, 6], np.float32),
        indices=np.array([1, 0], np.int64),
    )
    np.testing.assert_array_equal(actual["result"], [-11, -11])
    np.testing.assert_array_equal(actual["next"], [-5, -3])


def _fixed_if(choose: bool, recurrent: bool) -> ModelProto:
    tensor = helper.make_tensor_value_info
    shape = [2, 1, 1]
    direct = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["a"])],
        "direct",
        [],
        [tensor("a", TensorProto.FLOAT, shape)],
    )
    if recurrent:
        layer = helper.make_node("RNN", ["x", "W", "R"], ["", "b"], hidden_size=1)
        other = helper.make_graph(
            [layer],
            "state",
            [],
            [tensor("b", TensorProto.FLOAT, [1, 1, 1])],
            [
                numpy_helper.from_array(np.ones((1, 1, 1), np.float32), name)
                for name in ("W", "R")
            ],
        )
    else:
        other = helper.make_graph(
            [
                helper.make_node("Cast", ["x"], ["i"], to="INT32"),
                helper.make_node("Cast", ["i"], ["b"], to="FLOAT"),
            ],
            "truncate",
            [],
            [tensor("b", TensorProto.FLOAT, shape)],
        )
    node = helper.make_node(
        "If",
        ["choose"],
        ["y"],
        then_branch=direct,
        else_branch=other,
    )
    return helper.make_model(
        helper.make_graph(
            [node],
            "fixed",
            [tensor("x", TensorProto.FLOAT, shape)],
            [tensor("y", TensorProto.FLOAT, [None, 1, 1] if recurrent else shape)],
            [numpy_helper.from_array(np.array(choose), "choose")],
        ),
        opset_imports=[
            helper.make_opsetid(
                "", min(22, defs.onnx_opset_version()) if recurrent else 1
            )
        ],
    )


@pytest.mark.parametrize("choose", [False, True])
@pytest.mark.parametrize("recurrent", [False, True], ids=["cast", "rnn"])
def test_fixed_if_can_inline_without_reference_evaluation(
    tmp_path: Path,
    choose: bool,
    recurrent: bool,
) -> None:
    model = _fixed_if(choose, recurrent)
    checker.check_model(model, full_check=True)
    prepared = prepare_model(load_model(model))
    assert all(node.op_type != "If" for node in prepared.model.graph.node)
    native = compile_onnx(model, tmp_path).load()
    x = np.array([0.75, -1.5], np.float32).reshape(2, 1, 1)
    if choose:
        expected = x
    elif recurrent:
        expected = np.tanh(x[1:] + np.tanh(x[:1]))
    else:
        expected = np.trunc(x)
    np.testing.assert_allclose(native.run(x=x)["y"], expected, rtol=1e-6)


def test_runtime_if_cannot_choose_between_different_extents(tmp_path: Path) -> None:
    model = _fixed_if(True, recurrent=True)
    del model.graph.initializer[:]
    model.graph.input.append(
        helper.make_tensor_value_info("choose", TensorProto.BOOL, [])
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_fixed_if_untaken_random_branch_needs_no_generator(tmp_path: Path) -> None:
    model = _fixed_if(False, recurrent=False)
    direct = next(a.g for a in model.graph.node[0].attribute if a.name == "then_branch")
    direct.node[0].op_type = "RandomUniformLike"
    checker.check_model(model, full_check=True)
    x = np.array([0.75, -1.5], np.float32).reshape(2, 1, 1)
    compiled = compile_onnx(model, tmp_path).load()
    np.testing.assert_array_equal(compiled.run(x=x)["y"], np.trunc(x))
