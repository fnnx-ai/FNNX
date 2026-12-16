from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import GraphProto, ModelProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError


def _branch(name: str, count: int, optional: bool) -> GraphProto:
    tensor = helper.make_tensor_type_proto(TensorProto.INT32, None)
    seq = helper.make_sequence_type_proto(tensor)
    output = helper.make_value_info(
        name, helper.make_optional_type_proto(seq) if optional else seq
    )
    nodes = []
    if count:
        nodes.append(
            helper.make_node(
                "SequenceConstruct",
                ["data", "constant"][:count],
                [name + "_seq" if optional else name],
            )
        )
        if optional:
            nodes.append(helper.make_node("Optional", [name + "_seq"], [name]))
    else:
        nodes.append(helper.make_node("Optional", [], [name], type=seq))
    return helper.make_graph(nodes, name, [], [output])


def _conditional(optional: bool = False, n: int = 1) -> ModelProto:
    yes = _branch("yes", 2, optional)
    no = _branch("no", n, optional)
    tensor = helper.make_tensor_value_info
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "If", ["cond"], ["items"], then_branch=yes, else_branch=no
                )
            ],
            "branches",
            [
                tensor("data", TensorProto.INT32, [2, 3]),
                tensor("cond", TensorProto.BOOL, []),
            ],
            [helper.make_value_info("items", yes.output[0].type)],
            [numpy_helper.from_array(np.array(-9, dtype=np.int32), "constant")],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


@pytest.mark.parametrize("optional,count", [(False, 1), (True, 1), (True, 0)])
def test_lazy_sequence_branches_with_distinct_arities(
    tmp_path: Path, optional: bool, count: int
) -> None:
    artifact = compile_onnx(_conditional(optional, count), tmp_path)
    assert artifact.report["entrypoint"]["outputs"][0]["sequence_parts"] == 2
    native = artifact.load()
    for i, cond in enumerate([False, True, False, True]):
        data = np.arange(6, dtype=np.int32).reshape(2, 3) + i
        values = native.run(data=data, cond=np.bool_(cond))["items"]
        if not cond and not count:
            assert values is None
            continue
        assert len(values) == (2 if cond else count)
        np.testing.assert_array_equal(values[0], data)
        if cond:
            assert values[1].shape == ()
            assert values[1].item() == -9


def test_constant_constructor_is_not_stacked_as_a_tensor(tmp_path: Path) -> None:
    seq = helper.make_tensor_sequence_value_info("items", TensorProto.FLOAT, [2])
    x = np.arange(2, dtype=np.float32)
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("SequenceConstruct", ["x", "x", "x"], ["items"])],
            "stack",
            [],
            [seq],
            [numpy_helper.from_array(x, "x")],
        ),
        opset_imports=[helper.make_opsetid("", 11)],
    )
    native = compile_onnx(model, tmp_path).load()
    result = native.run()["items"]
    assert isinstance(result, list)
    assert len(result) == 3
    for item in result:
        np.testing.assert_array_equal(item, x)


def test_constructor_cannot_expose_an_intermediate_captured_by_if(
    tmp_path: Path,
) -> None:
    model = _conditional()
    model.graph.input[0].name = "x"
    model.graph.node.insert(0, helper.make_node("Neg", ["x"], ["data"]))
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_repeated_sequence_dimensions_share_static_storage(tmp_path: Path) -> None:
    inputs = {
        "a": np.arange(6, dtype=np.int32).reshape(2, 3),
        "b": np.arange(6, dtype=np.int32).reshape(3, 2),
        "c": np.arange(6, 12, dtype=np.int32).reshape(2, 3),
    }
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("SequenceConstruct", list(inputs), ["items"])],
            "repeated",
            [
                helper.make_tensor_value_info(name, TensorProto.INT32, array.shape)
                for name, array in inputs.items()
            ],
            [helper.make_tensor_sequence_value_info("items", TensorProto.INT32, None)],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    artifact = compile_onnx(model, tmp_path)
    assert artifact.report["memory"]["weights_bytes"] == 2 * 2 * 8
    items = artifact.load().run(inputs)["items"]
    for expected, item in zip(inputs.values(), items, strict=True):
        np.testing.assert_array_equal(item, expected)


def test_branch_captures_share_static_dimensions(tmp_path: Path) -> None:
    artifact = compile_onnx(_conditional(), tmp_path)
    assert artifact.report["memory"]["weights_bytes"] == 4 + 2 * 8
    native = artifact.load()
    data = np.arange(6, dtype=np.int32).reshape(2, 3)
    for condition in (True, False):
        item = native.run(data=data, cond=np.bool_(condition))["items"][0]
        np.testing.assert_array_equal(item, data)
