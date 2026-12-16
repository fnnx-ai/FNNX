from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("onnx")
np = pytest.importorskip("numpy")

from fnnx.extras.compilers.c import compile_onnx  # noqa: E402
from fnnx.extras.compilers.c.onnx.frontend import prepare_model  # noqa: E402
from fnnx.extras.compilers.c.onnx.loader import load_model  # noqa: E402
from onnx import GraphProto, ModelProto, TensorProto, helper  # noqa: E402
from onnx.reference import ReferenceEvaluator  # noqa: E402

_tensor = helper.make_tensor_value_info


def _nested(op: str) -> GraphProto:
    return helper.make_graph(
        [helper.make_node(op, ["sum"], ["branch_2"])],
        op,
        [],
        [_tensor("branch_2", TensorProto.FLOAT, [3])],
    )


def _conditional(take_nested: bool) -> ModelProto:
    nested = helper.make_graph(
        [
            helper.make_node("Add", ["branch_0", "branch_1"], ["sum"]),
            helper.make_node(
                "If",
                ["choice"],
                ["picked"],
                then_branch=_nested("Identity"),
                else_branch=_nested("Neg"),
            ),
        ],
        "nested",
        [],
        [_tensor("picked", TensorProto.FLOAT, [3])],
        initializer=[helper.make_tensor("branch_1", TensorProto.FLOAT, [3], [3, 5, 7])],
    )
    direct = helper.make_graph(
        [
            helper.make_node("Neg", ["branch_0"], ["neg"]),
            helper.make_node("Concat", ["branch_0", "neg"], ["both"], axis=0),
        ],
        "direct",
        [],
        [_tensor("both", TensorProto.FLOAT, [6])],
    )
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Not", ["flag"], ["condition"]),
                helper.make_node(
                    "If", ["condition"], ["y"], then_branch=nested, else_branch=direct
                ),
            ],
            "outer",
            [
                _tensor("branch_0", TensorProto.FLOAT, [3]),
                _tensor("choice", TensorProto.BOOL, []),
            ],
            [_tensor("y", TensorProto.FLOAT, [None])],
            initializer=[
                helper.make_tensor("flag", TensorProto.BOOL, [], [not take_nested])
            ],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )


@pytest.mark.parametrize("take_nested", [True, False])
def test_constant_branch_resolves_output_shape_preserving_runtime_captures(
    tmp_path: Path, take_nested: bool
) -> None:
    model = _conditional(take_nested)
    original = model.SerializeToString()
    prepared = prepare_model(load_model(model))
    assert sum(node.op_type == "If" for node in prepared.model.graph.node) == int(
        take_nested
    )
    artifact = compile_onnx(model, tmp_path)
    assert model.SerializeToString() == original
    assert artifact.report["entrypoint"]["outputs"][0]["shape"] == [
        3 if take_nested else 6
    ]
    compiled = artifact.load()
    reference = ReferenceEvaluator(model)
    for choice in (True, False):
        for value in (1, -3):
            feeds = {
                "branch_0": np.full(3, value, dtype=np.float32),
                "choice": np.array(choice),
            }
            expected = reference.run(None, feeds)
            assert isinstance(expected, list)
            np.testing.assert_array_equal(compiled.run(feeds)["y"], expected[0])


def test_inline_reused_local_names_in_adjacent_branches(tmp_path: Path) -> None:
    model = _conditional(True)
    other = model.graph.node.add()
    other.CopyFrom(model.graph.node[1])
    other.output[0] = "second"
    model.graph.output.append(_tensor("second", TensorProto.FLOAT, [None]))
    for attr in other.attribute:
        if attr.name == "then_branch":
            attr.g.initializer[0].float_data[:] = [5.0, 7.0, 11.0]
        else:
            attr.g.node[-1].output[0] = attr.g.output[0].name = "other_dead_branch"
    compiled = compile_onnx(model, tmp_path).load()
    result = compiled.run(branch_0=np.ones(3, dtype=np.float32), choice=np.array(False))
    np.testing.assert_array_equal(result["y"], [-4, -6, -8])
    np.testing.assert_array_equal(result["second"], [-6, -8, -12])
