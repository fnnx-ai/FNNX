from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, ValueInfoProto, helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError


def _loop(
    *,
    compute: bool,
    prefix: bool = True,
    length: bool = False,
) -> ModelProto:
    dtype = TensorProto.DOUBLE
    tensor = helper.make_tensor_value_info

    def sequence(name: str) -> ValueInfoProto:
        return helper.make_tensor_sequence_value_info(name, dtype, None)

    node = helper.make_node
    inputs = [sequence("stream"), tensor("go", TensorProto.BOOL, [])]
    nodes = []
    if prefix:
        inputs.append(sequence("before"))
    else:
        nodes.append(node("SequenceEmpty", [], ["before"], dtype=dtype))
    if length:
        nodes.append(node("SequenceLength", ["stream"], ["limit"]))
    else:
        inputs.append(tensor("limit", TensorProto.INT64, []))
    parts = [
        node("Identity", ["iteration"], ["index"]),
        node("Identity", ["carried"], ["saved"]),
        node("SequenceAt", ["stream", "index"], ["sample"]),
    ]
    if compute:
        inputs.append(tensor("weight", dtype, ["width"]))
        parts.append(node("Mul", ["weight", "sample"], ["result"]))
    else:
        parts.append(node("Identity", ["sample"], ["result"]))
    parts.extend(
        (
            node("SequenceInsert", ["saved", "result"], ["appended"]),
            node("Identity", ["appended"], ["next"]),
            node("Identity", ["cond"], ["continue"]),
        )
    )
    body = helper.make_graph(
        parts,
        "carry",
        [
            tensor("iteration", TensorProto.INT64, []),
            tensor("cond", TensorProto.BOOL, []),
            sequence("carried"),
        ],
        [tensor("continue", TensorProto.BOOL, []), sequence("next")],
    )
    nodes.append(node("Loop", ["limit", "go", "before"], ["output"], body=body))
    return helper.make_model(
        helper.make_graph(nodes, "scan", inputs, [sequence("output")]),
        opset_imports=[helper.make_opsetid("", 18)],
    )


@pytest.mark.parametrize("compute", [True, False])
@pytest.mark.parametrize("prefix", [True, False])
def test_dynamic_loop_appends_independent_results(
    tmp_path: Path, compute: bool, prefix: bool
) -> None:
    artifact = compile_onnx(_loop(compute=compute, prefix=prefix), tmp_path)
    native = artifact.load()
    before = [np.array(7.0), np.ones((3, 4, 0))] if prefix else []
    weight = np.array([0.5, 2.0, -0.75])
    stream = [
        np.arange(6.0).reshape(2, 3),
        np.array(-1.0),
        np.empty((3, 0, 1)),
        np.arange(3.0),
    ]
    feeds: dict[str, object] = {"stream": stream}
    if prefix:
        feeds["before"] = before
    if compute:
        feeds["weight"] = weight
    for go, limit in (
        (True, 0),
        (False, 20),
        (True, 1),
        (True, 4),
        (True, 2),
        (True, -1),
    ):
        result = native.run(
            feeds,
            limit=np.int64(limit),
            go=np.bool_(go),
        )["output"]
        outputs = stream[: max(limit, 0)] if go else []
        if compute:
            outputs = [weight * x for x in outputs]
        for got, want in zip(result, before + outputs, strict=True):
            np.testing.assert_array_equal(got, want)
    with pytest.raises(HarnessError, match="status 1"):
        native.run(
            feeds,
            limit=np.int64(5),
            go=np.bool_(True),
        )


def test_sequence_length_can_control_a_scan(tmp_path: Path) -> None:
    native = compile_onnx(
        _loop(compute=False, prefix=False, length=True), tmp_path
    ).load()
    for items in ([], [np.ones((2, 0))], [np.ones(()), np.arange(4.0)]):
        result = native.run(stream=items, go=np.bool_(True))["output"]
        for got, want in zip(result, items, strict=True):
            np.testing.assert_array_equal(got, want)


def test_empty_sequence_output_preserves_zero_items(tmp_path: Path) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("SequenceEmpty", [], ["empty"], dtype=TensorProto.FLOAT)],
            "empty",
            [],
            [helper.make_tensor_sequence_value_info("empty", TensorProto.FLOAT, [2])],
        ),
        opset_imports=[helper.make_opsetid("", 11)],
    )
    assert compile_onnx(model, tmp_path).load().run()["empty"] == []


def test_non_independent_state_and_control_are_rejected(tmp_path: Path) -> None:
    model = _loop(compute=False, prefix=False)
    body = model.graph.node[-1].attribute[0].g
    body.node[2].input[0] = "saved"
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
    body.node[2].input[0] = "stream"
    body.node[-1].op_type = "Not"
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
