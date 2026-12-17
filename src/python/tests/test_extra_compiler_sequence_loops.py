import ctypes
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, ValueInfoProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError
from fnnx.extras.compilers.c.sequence_view import TensorView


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


def _optional_loop(count: int) -> ModelProto:
    model = _loop(compute=False)
    body = model.graph.node[0].attribute[0].g
    seq = helper.make_sequence_type_proto(
        helper.make_tensor_type_proto(TensorProto.DOUBLE, None)
    )
    optional = helper.make_optional_type_proto(seq)
    model.graph.input[2].type.CopyFrom(optional)
    body.input[2].type.CopyFrom(optional)
    getter = helper.make_graph(
        [helper.make_node("OptionalGetElement", ["carried"], ["value"])],
        "present",
        [],
        [helper.make_value_info("value", seq)],
    )
    values = [
        helper.make_node(
            "Constant",
            [],
            [f"v{i}"],
            value=numpy_helper.from_array(np.array([1.0, i])),
        )
        for i in range(count)
    ]
    default = helper.make_graph(
        [
            *values,
            helper.make_node(
                "SequenceConstruct", [f"v{i}" for i in range(count)], ["list"]
            ),
        ],
        "missing",
        [],
        [helper.make_value_info("list", seq)],
    )
    body.node[1].CopyFrom(
        helper.make_node("OptionalHasElement", ["carried"], ["exists"])
    )
    body.node.insert(
        2,
        helper.make_node(
            "If", ["exists"], ["saved"], then_branch=getter, else_branch=default
        ),
    )
    return model


def test_optional_loop_defaults_are_immutable_static_weights(tmp_path: Path) -> None:
    count = 8
    artifact = compile_onnx(_optional_loop(count), tmp_path)
    header = artifact.header_path.read_text(encoding="utf-8")
    assert "static const fnnx_tensor_view defaults[8]" in header
    assert "8 * sizeof(fnnx_tensor_view)" in header
    memory = artifact.report["memory"]
    expected = count * (16 + ctypes.sizeof(TensorView)) + 8
    assert memory["weights_bytes"] == memory["static_bytes"] == expected
    assert memory["arena_bytes"] == 0
    native = artifact.load()
    stream = [np.arange(5.0)]
    for prefix in (None, [], [np.array(7.0)], None):
        result = native.run(
            stream=stream, before=prefix, limit=np.int64(1), go=np.bool_(True)
        )["output"]
        initial = (
            [np.array([1.0, i]) for i in range(count)] if prefix is None else prefix
        )
        for got, want in zip(result, initial + stream, strict=True):
            np.testing.assert_array_equal(got, want)
    with pytest.raises(HarnessError, match="status 1"):
        native.run(stream=stream, before=None, limit=np.int64(0), go=np.bool_(True))
