from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError


def _optional(shape: list[int], guarded: bool, version: int = 18) -> ModelProto:
    tensor = helper.make_tensor_value_info
    dtype = TensorProto.FLOAT
    optional = helper.make_optional_type_proto(
        helper.make_tensor_type_proto(dtype, shape)
    )
    inputs = [helper.make_value_info("x", optional)]
    outputs = [tensor("present", TensorProto.BOOL, []), tensor("value", dtype, shape)]
    nodes = [helper.make_node("OptionalHasElement", ["x"], ["present"])]
    if guarded:
        inputs.append(tensor("fallback", dtype, shape))
        yes = helper.make_graph(
            [helper.make_node("OptionalGetElement", ["x"], ["unwrapped"])],
            "yes",
            [],
            [tensor("unwrapped", dtype, shape)],
        )
        no = helper.make_graph(
            [helper.make_node("Neg", ["fallback"], ["default"])],
            "no",
            [],
            [tensor("default", dtype, shape)],
        )
        nodes.append(
            helper.make_node(
                "If", ["present"], ["value"], then_branch=yes, else_branch=no
            )
        )
    else:
        nodes.append(helper.make_node("OptionalGetElement", ["x"], ["value"]))
    return helper.make_model(
        helper.make_graph(nodes, "nullable", inputs, outputs),
        opset_imports=[helper.make_opsetid("", version)],
    )


@pytest.mark.parametrize("shape", [[], [0], [2, 3]])
@pytest.mark.parametrize("version", [15, 18, 24])
def test_optional_presence_guards_lazy_get(
    tmp_path: Path, shape: list[int], version: int
) -> None:
    result = compile_onnx(_optional(shape, True, version), tmp_path)
    x_spec, fallback_spec = result.report["entrypoint"]["inputs"]
    assert x_spec["nullable"] and "nullable" not in fallback_spec
    assert f"#define {x_spec['macro']}_NULLABLE 1" in result.header_path.read_text()
    native = result.load()
    value = np.full(shape, 7, dtype=np.float32)
    fallback = np.full(shape, 3, dtype=np.float32)
    for feeds in ({}, {"x": value}, {"x": None}, {"x": value}):
        outputs = native.run({**feeds, "fallback": fallback})
        supplied = feeds.get("x") is not None
        assert outputs["present"].item() is supplied
        np.testing.assert_array_equal(
            outputs["value"], value if supplied else -fallback
        )
    with pytest.raises(HarnessError, match="missing"):
        native.run(x=value)


@pytest.mark.parametrize("size", [0, 3])
def test_unconditional_get_returns_an_error_for_absent_input(
    tmp_path: Path, size: int
) -> None:
    native = compile_onnx(_optional([size], False), tmp_path).load()
    for inputs in ({}, {"x": None}):
        with pytest.raises(HarnessError, match="status 1"):
            native.run(inputs)
    x = np.arange(size, dtype=np.float32)
    np.testing.assert_array_equal(native.run(x=x)["value"], x)
    with pytest.raises(HarnessError, match="shape"):
        native.run(x=np.empty((1, size), dtype=np.float32))
    with pytest.raises(HarnessError, match="dtype"):
        native.run(x=x.astype(np.float64))


def test_unguarded_tensor_operations_cannot_consume_optional_values(
    tmp_path: Path,
) -> None:
    model = _optional([3], False)
    model.graph.node[1].op_type = "Neg"
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_unknown_optional_layout_is_not_treated_as_scalar(tmp_path: Path) -> None:
    model = _optional([3], False)
    model.graph.input[0].type.optional_type.elem_type.tensor_type.ClearField("shape")
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
