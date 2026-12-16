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
