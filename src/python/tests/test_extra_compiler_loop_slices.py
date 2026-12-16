from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError


def _window(
    first: int,
    last: int,
    stride: int,
    *,
    axis: int = -2,
    constant: np.ndarray | None = None,
) -> ModelProto:
    dtype = TensorProto.INT32
    tensor = helper.make_tensor_value_info
    seq = helper.make_tensor_sequence_value_info
    node = helper.make_node
    inputs = [
        tensor("n", TensorProto.INT64, []),
        seq("prefix", dtype, []),
    ]
    constants = {
        "start": np.int64(first),
        "end": np.int64(last),
        "stride": np.array([stride], dtype=np.int64),
        "axis": np.array([axis], dtype=np.int64),
        "expand": np.array([0], dtype=np.int64),
    }
    nodes = [
        node("Constant", [], [key], value=numpy_helper.from_array(np.asarray(value)))
        for key, value in constants.items()
    ]
    if constant is not None:
        nodes.append(
            node("Constant", [], ["data"], value=numpy_helper.from_array(constant))
        )
    else:
        inputs.append(tensor("data", dtype, [None, None, None]))
    nodes.extend(
        (
            node("Sub", ["i", "start"], ["a"]),
            node("Add", ["end", "i"], ["b"]),
            node("Unsqueeze", ["a", "expand"], ["starts"]),
            node("Unsqueeze", ["b", "expand"], ["ends"]),
            node("Slice", ["data", "starts", "ends", "axis", "stride"], ["piece"]),
            node("SequenceInsert", ["previous", "piece"], ["items"]),
            node("Identity", ["enabled"], ["next"]),
        )
    )
    body = helper.make_graph(
        nodes,
        "window",
        [
            tensor("i", TensorProto.INT64, []),
            tensor("enabled", TensorProto.BOOL, []),
            seq("previous", dtype, None),
        ],
        [
            tensor("next", TensorProto.BOOL, []),
            seq("items", dtype, None),
        ],
    )
    graph = helper.make_graph(
        [node("Loop", ["n", "", "prefix"], ["result"], body=body)],
        "windows",
        inputs,
        [seq("result", dtype, None)],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])


@pytest.mark.parametrize(
    "first,last,step", [(2, 5, 2), (0, -5, -1), (-5, 0, -2), (0, 2, 2**63 - 1)]
)
@pytest.mark.parametrize("constant", [True, False])
def test_arbitrary_window_offsets_and_strides(
    tmp_path: Path, first: int, last: int, step: int, constant: bool
) -> None:
    x = np.arange(42, dtype=np.int32).reshape(2, 7, 3)
    model = _window(first, last, step, constant=x if constant else None)
    native = compile_onnx(model, tmp_path).load()
    for data in [x] if constant else [x, x[:, :0], x.transpose(1, 2, 0)]:
        prefix = [np.array(4, dtype=np.int32)]
        feeds: dict[str, object] = {"prefix": prefix}
        if not constant:
            feeds["data"] = data
        for n in (0, 1, 10):
            results = native.run(feeds, n=np.int64(n))["result"]
            expected = prefix + [data[:, i - first : i + last : step] for i in range(n)]
            for actual, desired in zip(results, expected, strict=True):
                np.testing.assert_array_equal(actual, desired)


def test_slice_overflow_and_invalid_axes_are_checked(tmp_path: Path) -> None:
    x = np.ones((2, 3, 4), dtype=np.int32)
    native = compile_onnx(_window(0, 2**63 - 1, 1), tmp_path).load()
    np.testing.assert_array_equal(
        native.run(n=np.int64(1), prefix=[], data=x)["result"][0], x
    )
    with pytest.raises(HarnessError, match="status 1"):
        native.run(n=np.int64(2), prefix=[], data=x)
    with pytest.raises(CompileError):
        compile_onnx(_window(0, 1, 0), tmp_path)
    with pytest.raises(CompileError):
        compile_onnx(_window(0, 1, 1, axis=3), tmp_path)


def _conditional_window(inverse: bool) -> ModelProto:
    x = np.arange(36, dtype=np.int32).reshape(2, 6, 3)
    model = _window(0, 2, 1, constant=x)
    graph = model.graph
    body = graph.node[0].attribute[0].g
    seq = helper.make_sequence_type_proto(
        helper.make_tensor_type_proto(TensorProto.INT32, [])
    )
    opt = helper.make_optional_type_proto(seq)
    graph.input[1].type.CopyFrom(opt)
    body.input[2].type.CopyFrom(opt)
    body.output[1].type.CopyFrom(seq)
    node = helper.make_node
    present = helper.make_graph(
        [node("OptionalGetElement", ["previous"], ["passed"])],
        "existing",
        [],
        [helper.make_value_info("passed", seq)],
    )
    missing = helper.make_graph(
        [
            node(
                "Constant",
                [],
                ["x"],
                value=numpy_helper.from_array(np.array(-7, dtype=np.int32)),
            ),
            node(
                "Constant",
                [],
                ["y"],
                value=numpy_helper.from_array(np.array(-9, dtype=np.int32)),
            ),
            node("SequenceConstruct", ["x", "y"], ["fallback"]),
        ],
        "defaults",
        [],
        [helper.make_value_info("fallback", seq)],
    )
    prep = [node("OptionalHasElement", ["previous"], ["available"])]
    if inverse:
        prep.append(node("Not", ["available"], ["absent"]))
    prep.append(
        node(
            "If",
            ["absent" if inverse else "available"],
            ["ready"],
            then_branch=missing if inverse else present,
            else_branch=present if inverse else missing,
        )
    )
    body.node[-2].input[0] = "ready"
    for i, step in enumerate(prep):
        body.node.insert(i, step)
    return model


@pytest.mark.parametrize("inverse", [False, True])
def test_optional_defaults_applied_once_on_first_iteration(
    tmp_path: Path, inverse: bool
) -> None:
    artifact = compile_onnx(_conditional_window(inverse), tmp_path)
    native = artifact.load()
    data = np.arange(36, dtype=np.int32).reshape(2, 6, 3)
    for prefix in (None, [], [np.array(6, dtype=np.int32)]):
        output = native.run(prefix=prefix, n=np.int64(4))["result"]
        wanted = [np.int32(-7), np.int32(-9)] if prefix is None else prefix
        for got, expected in zip(
            output, [*wanted, *(data[:, i : i + 2] for i in range(4))], strict=True
        ):
            np.testing.assert_array_equal(got, expected)
    with pytest.raises(HarnessError, match="status 1"):
        native.run(n=np.int64(0))
    with pytest.raises(HarnessError, match="status 1"):
        native.run(n=np.int64(2), prefix=[np.zeros(1, dtype=np.int32)])
    with pytest.raises(HarnessError, match="dtype"):
        native.run(n=np.int64(2), prefix=[np.int64(4)])
    assert native.run(n=np.int64(0), prefix=[])["result"] == []


def test_reject_inconsistent_loop_contracts_and_carried_item_reads(
    tmp_path: Path,
) -> None:
    model = _conditional_window(False)
    model.graph.output[0].CopyFrom(
        helper.make_tensor_sequence_value_info("result", TensorProto.INT32, [2])
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
    model = _conditional_window(False)
    model.graph.node[0].attribute[0].g.output[
        1
    ].type.sequence_type.elem_type.tensor_type.elem_type = TensorProto.FLOAT
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
    model = _conditional_window(True)
    body = model.graph.node[0].attribute[0].g
    body.node.insert(3, helper.make_node("SequenceAt", ["ready", "i"], ["read"]))
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
