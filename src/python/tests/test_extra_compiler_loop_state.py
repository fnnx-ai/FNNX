from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import HarnessError


def _coupled(
    width: int | str,
    length: int | None,
    *,
    nested: bool = False,
) -> ModelProto:
    tensor = helper.make_tensor_value_info
    scalar = TensorProto.INT64
    flag = TensorProto.BOOL
    vector = TensorProto.FLOAT
    inputs = [
        tensor("count", scalar, []),
        tensor("initial", flag, []),
        tensor("stop", scalar, []),
        tensor("x", vector, [width]),
        tensor("z", vector, [width]),
    ]
    outputs = [tensor(name, vector, [width]) for name in ("first", "second")]
    arguments = [
        tensor("iteration", scalar, []),
        tensor("active", flag, []),
        tensor("a", vector, [width]),
        tensor("b", vector, [width]),
    ]
    results = [
        tensor("more", flag, []),
        tensor("left", vector, [width]),
        tensor("right", vector, [width]),
    ]
    update = helper.make_node("Add", ["a", "b"], ["left"])
    constants = []
    if nested:
        inner = helper.make_graph(
            [
                helper.make_node("Identity", ["running"], ["again"]),
                helper.make_node("Add", ["carry", "b"], ["sum_ab"]),
            ],
            "one_step",
            [
                tensor("i", scalar, []),
                tensor("running", flag, []),
                tensor("carry", vector, [width]),
            ],
            [tensor("again", flag, []), tensor("sum_ab", vector, [width])],
        )
        constants.append(helper.make_tensor("one", scalar, [], [1]))
        update = helper.make_node("Loop", ["one", "", "a"], ["left"], body=inner)
    nodes = [
        helper.make_node("Less", ["iteration", "stop"], ["more"]),
        update,
        helper.make_node("Sub", ["a", "b"], ["right"]),
    ]
    if length is not None:
        nodes.extend(
            [
                helper.make_node("Mul", ["left", "b"], ["product"]),
                helper.make_node("Neg", ["a"], ["negative"]),
            ]
        )
        for name in ("product", "negative"):
            results.append(tensor(name, vector, [width]))
            outputs.append(tensor(name + "_scan", vector, [length, width]))
    body = helper.make_graph(nodes, "coupled", arguments, results)
    loop = helper.make_node(
        "Loop",
        ["count", "initial", "x", "z"],
        [out.name for out in outputs],
        body=body,
    )
    return helper.make_model(
        helper.make_graph([loop], "swaps", inputs, outputs, initializer=constants),
        opset_imports=[helper.make_opsetid("", 18)],
    )


def _inputs(
    width: int, count: int, stop: int, initial: bool = True
) -> dict[str, np.typing.NDArray[np.generic]]:
    return {
        "count": np.array(count, np.int64),
        "initial": np.array(initial),
        "stop": np.array(stop, np.int64),
        "x": np.arange(width, dtype=np.float32) - 2,
        "z": np.arange(width, dtype=np.float32) * 2 + 1,
    }


def _check(
    inputs: dict[str, np.typing.NDArray[np.generic]],
    outputs: dict[str, np.typing.NDArray[np.generic]],
    steps: int,
) -> None:
    a = np.asarray(inputs["x"], dtype=np.float32)
    b = np.asarray(inputs["z"], dtype=np.float32)
    products = np.empty((steps, a.size), dtype=np.float32)
    negatives = np.empty_like(products)
    for i in range(steps):
        negatives[i] = -a
        products[i] = (a + b) * b
        a, b = a + b, a - b
    np.testing.assert_array_equal(outputs["first"], a)
    np.testing.assert_array_equal(outputs["second"], b)
    if "product_scan" in outputs:
        np.testing.assert_array_equal(outputs["product_scan"], products)
        np.testing.assert_array_equal(outputs["negative_scan"], negatives)


def test_loop_writes_scan_rows_directly_and_swaps_states(tmp_path: Path) -> None:
    result = compile_onnx(_coupled(64, 5), tmp_path)
    # Two vector alternates, one int64 counter and two boolean conditions.
    assert result.report["memory"]["arena_bytes"] == 2 * 64 * 4 + 8 + 2
    text = result.header_path.read_text()
    step = text.split("while (", 1)[1].split("++swaps_loop_iteration", 1)[0]
    assert "memcpy(" not in step
    native = result.load()
    for count, stop in ((6, 8), (2, 8), (6, 4), (5, 9)):
        inputs = _inputs(64, count, stop)
        if min(count, stop + 1) != 5:
            with pytest.raises(HarnessError, match="status 1"):
                native.run(inputs)
        else:
            _check(inputs, native.run(inputs), 5)


@pytest.mark.parametrize("nested", [False, True])
def test_loop_preserves_old_states_and_captures_across_back_edges(
    tmp_path: Path, nested: bool
) -> None:
    model = _coupled("width", None, nested=nested)
    native = compile_onnx(model, tmp_path, runtime_dims={"width": 9}).load()
    for width in (9, 1, 4, 7):
        for count, stop, active in (
            (5, 9, True),
            (8, 3, True),
            (0, 0, True),
            (2, 9, False),
        ):
            inputs = _inputs(width, count, stop, active)
            original = {key: value.copy() for key, value in inputs.items()}
            out = native.run(inputs)
            _check(original, out, min(count, stop + 1) if active else 0)
            for key, value in original.items():
                np.testing.assert_array_equal(inputs[key], value)


@pytest.mark.parametrize(("width", "length"), [(0, 3), (4, 0), (0, 0)])
def test_empty_loop_rows_need_no_pointer_offsets(
    tmp_path: Path, width: int, length: int
) -> None:
    result = compile_onnx(_coupled(width, length), tmp_path)
    assert "product_scan +" not in result.header_path.read_text()
    feeds = _inputs(width, length, length)
    _check(feeds, result.load().run(feeds), length)
