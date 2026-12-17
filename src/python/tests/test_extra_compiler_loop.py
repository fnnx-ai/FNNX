from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, checker, defs, helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError


def _fibonacci(
    length: int | None, *, count: bool = True, condition: bool = True, opset: int = 18
) -> ModelProto:
    tensor = helper.make_tensor_value_info
    integer = TensorProto.INT64
    # Add and Neg accepted only floating-point state before opset 6.
    state = TensorProto.FLOAT if opset < 6 else integer
    step_inputs = [
        tensor("step", integer, []),
        tensor("active", TensorProto.BOOL, []),
        tensor("a", state, []),
        tensor("b", state, []),
    ]
    step_outputs = [
        tensor("more", TensorProto.BOOL, []),
        tensor("left", state, []),
        tensor("right", state, []),
    ]
    # Less accepted int64 from opset 9. For nonnegative stops, testing
    # inequality at each step gives the same first false condition.
    if opset < 9:
        comparison = [
            helper.make_node("Equal", ["step", "stop"], ["done"]),
            helper.make_node("Not", ["done"], ["more"]),
        ]
    else:
        comparison = [helper.make_node("Less", ["step", "stop"], ["more"])]
    nodes = [
        *comparison,
        helper.make_node("Identity", ["b"], ["left"]),
        helper.make_node("Add", ["a", "b"], ["right"]),
    ]
    inputs = [tensor("seed", state, []), tensor("stop", integer, [])]
    outputs = [tensor("out_a", state, []), tensor("out_b", state, [])]
    if count:
        inputs.append(tensor("count", integer, []))
    if condition:
        inputs.append(tensor("initial", TensorProto.BOOL, []))
    if length is not None:
        step_outputs.append(tensor("copy", state, []))
        nodes.append(helper.make_node("Identity", ["a"], ["copy"]))
        outputs.append(tensor("series", state, [length]))
    body = helper.make_graph(nodes, "recur", step_inputs, step_outputs)
    loop = helper.make_node(
        "Loop",
        ["count" if count else "", "initial" if condition else "", "first", "seed"],
        [out.name for out in outputs],
        body=body,
    )
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("Neg", ["seed"], ["first"]), loop],
            "recurrence",
            inputs,
            outputs,
        ),
        opset_imports=[helper.make_opsetid("", opset)],
    )


@pytest.mark.parametrize("opset", range(1, defs.onnx_opset_version() + 1))
def test_loop_checks_both_termination_conditions(tmp_path: Path, opset: int) -> None:
    model = _fibonacci(6, opset=opset)
    checker.check_model(model, full_check=True)
    native = compile_onnx(model, tmp_path).load()
    inputs = {
        "seed": np.array(2, dtype=np.float32 if opset < 6 else np.int64),
        "stop": np.array(9, dtype=np.int64),
        "count": np.array(6, dtype=np.int64),
        "initial": np.array(True),
    }
    for count, stop in ((6, 9), (12, 5), (6, 5)):
        result = native.run(
            {**inputs, "count": np.array(count), "stop": np.array(stop)}
        )
        assert result["series"].dtype == inputs["seed"].dtype
        np.testing.assert_array_equal(result["series"], [-2, 2, 0, 2, 2, 4])
        assert result["out_a"] == 6 and result["out_b"] == 10
    for name, value in (("count", 7), ("count", -1), ("stop", 0), ("initial", False)):
        with pytest.raises(HarnessError, match="status 1"):
            native.run({**inputs, name: np.array(value)})
    np.testing.assert_array_equal(native.run(inputs)["series"], [-2, 2, 0, 2, 2, 4])


@pytest.mark.parametrize("condition", [False, True])
def test_loop_updates_all_states_simultaneously(
    tmp_path: Path, condition: bool
) -> None:
    native = compile_onnx(_fibonacci(None, condition=condition), tmp_path).load()
    for count in (12, 0, 1, 2, 9, -1):
        inputs = {"seed": np.array(3), "stop": np.array(3), "count": np.array(count)}
        if condition:
            inputs["initial"] = np.array(True)
        a, b = -3, 3
        for _ in range(min(count, 4) if condition else count):
            a, b = b, a + b
        result = native.run(inputs)
        assert result["out_a"] == a and result["out_b"] == b


def test_scan_capacity_bounds_a_while_loop(tmp_path: Path) -> None:
    native = compile_onnx(_fibonacci(2, count=False), tmp_path).load()
    inputs = {"seed": np.array(4), "stop": np.array(1), "initial": np.array(True)}
    np.testing.assert_array_equal(native.run(inputs)["series"], [-4, 4])
    with pytest.raises(HarnessError, match="status 1"):
        native.run({**inputs, "stop": np.array(7)})


def test_empty_scan_preserves_initial_states(tmp_path: Path) -> None:
    native = compile_onnx(_fibonacci(0), tmp_path).load()
    inputs = {
        "seed": np.array(7),
        "stop": np.array(0),
        "count": np.array(3),
        "initial": np.array(False),
    }
    result = native.run(inputs)
    assert result["out_a"] == -7 and result["out_b"] == 7
    assert result["series"].shape == (0,)
    with pytest.raises(HarnessError, match="status 1"):
        native.run({**inputs, "initial": np.array(True)})


def test_loop_rejects_unbounded_condition_only_execution(tmp_path: Path) -> None:
    with pytest.raises(CompileError, match="trip count"):
        compile_onnx(_fibonacci(None, count=False), tmp_path)


def test_loop_rejects_unfixed_scan_lengths(tmp_path: Path) -> None:
    model = _fibonacci(3)
    model.graph.output[-1].type.tensor_type.shape.dim[0].ClearField("dim_value")
    with pytest.raises(CompileError, match="Loop"):
        compile_onnx(model, tmp_path)


def test_loop_rejects_invalid_count_type(tmp_path: Path) -> None:
    model = _fibonacci(2)
    model.graph.input[-2].type.tensor_type.elem_type = TensorProto.FLOAT
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_loop_rejects_non_invariant_state(tmp_path: Path) -> None:
    model = _fibonacci(2)
    model.graph.output[0].type.tensor_type.shape.dim.add().dim_value = 2
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def _slice_broadcast(width: int) -> ModelProto:
    tensor = helper.make_tensor_value_info
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Slice", ["data", "starts", "ends"], ["part"]),
                helper.make_node("Mul", ["part", "scale"], ["result"]),
            ],
            "slice_broadcast",
            [
                tensor("data", TensorProto.FLOAT, [7]),
                tensor("starts", TensorProto.INT64, [1]),
                tensor("ends", TensorProto.INT64, [1]),
                tensor("scale", TensorProto.FLOAT, [width]),
            ],
            [tensor("result", TensorProto.FLOAT, [3])],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


def test_unique_broadcast_extent_can_constrain_runtime_slice(tmp_path: Path) -> None:
    native = compile_onnx(_slice_broadcast(1), tmp_path).load()
    inputs = {
        "data": np.arange(7, dtype=np.float32),
        "starts": np.array([2], dtype=np.int64),
        "ends": np.array([5], dtype=np.int64),
        "scale": np.array([4], dtype=np.float32),
    }
    np.testing.assert_array_equal(native.run(inputs)["result"], [8, 12, 16])
    with pytest.raises(HarnessError, match="status 1"):
        native.run({**inputs, "ends": np.array([6], dtype=np.int64)})


def test_ambiguous_broadcast_extent_cannot_fix_slice_shape(tmp_path: Path) -> None:
    with pytest.raises(CompileError, match="Slice"):
        compile_onnx(_slice_broadcast(3), tmp_path)
