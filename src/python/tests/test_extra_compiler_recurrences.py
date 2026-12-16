"""Model-level Scan tests with independent NumPy state updates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto as T, ValueInfoProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import HarnessError


def _tensor(name: str, *shape: int | str) -> ValueInfoProto:
    return helper.make_tensor_value_info(name, T.FLOAT, list(shape))


def _weights(seed: int, shape: tuple[int, ...]) -> NDArray[np.float32]:
    return np.random.default_rng(seed).normal(0, 0.15, shape).astype(np.float32)


def _lstm(length: int | str, full: bool) -> ModelProto:
    op = helper.make_node
    nodes = [
        op("Concat", ["sample", "hidden"], ["joined"], axis=1),
        op("MatMul", ["joined", "weights"], ["linear"]),
        op("Add", ["linear", "bias"], ["logits"]),
        op("Split", ["logits"], ["i", "f", "g", "o"], axis=1, num_outputs=4),
        op("Sigmoid", ["i"], ["input_gate"]),
        op("Sigmoid", ["f"], ["forget_gate"]),
        op("Tanh", ["g"], ["candidate"]),
        op("Sigmoid", ["o"], ["output_gate"]),
        op("Mul", ["forget_gate", "cell"], ["retained"]),
        op("Mul", ["input_gate", "candidate"], ["update"]),
        op("Add", ["retained", "update"], ["next_cell"]),
        op("Tanh", ["next_cell"], ["activated"]),
        op("Mul", ["output_gate", "activated"], ["next_hidden"]),
    ]
    outputs = [_tensor("h", 2, 5), _tensor("c", 2, 5)]
    body_outputs = [_tensor("next_hidden", 2, 5), _tensor("next_cell", 2, 5)]
    if full:
        nodes.append(op("Identity", ["next_hidden"], ["frame"]))
        body_outputs.append(_tensor("frame", 2, 5))
        outputs.append(_tensor("history", 2, length, 5))
    body = helper.make_graph(
        nodes,
        "lstm_cell",
        [_tensor("hidden", 2, 5), _tensor("cell", 2, 5), _tensor("sample", 2, 3)],
        body_outputs,
    )
    scan = op(
        "Scan",
        ["h0", "c0", "x"],
        [out.name for out in outputs],
        body=body,
        num_scan_inputs=1,
        scan_input_axes=[1],
    )
    if full:
        scan.attribute.append(helper.make_attribute("scan_output_axes", [1]))
    return helper.make_model_gen_version(
        helper.make_graph(
            [op("Add", ["base", "offset"], ["bias"]), scan],
            "gated",
            [
                _tensor("x", 2, length, 3),
                _tensor("h0", 2, 5),
                _tensor("c0", 2, 5),
                _tensor("offset", 20),
            ],
            outputs,
            initializer=[
                numpy_helper.from_array(_weights(725, (8, 20)), "weights"),
                numpy_helper.from_array(_weights(98, (20,)), "base"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


def _lstm_inputs(length: int) -> dict[str, NDArray[np.float32]]:
    return {
        "x": _weights(15, (2, length, 3)),
        "h0": _weights(84, (2, 5)),
        "c0": _weights(19, (2, 5)),
        "offset": _weights(102, (20,)),
    }


def _unroll_lstm(
    x: NDArray[np.float32],
    h0: NDArray[np.float32],
    c0: NDArray[np.float32],
    offset: NDArray[np.float32],
) -> dict[str, NDArray[np.float32]]:
    kernel = _weights(725, (8, 20))
    bias = _weights(98, (20,)) + offset
    hidden, cell = h0, c0
    history = []
    for frame in x.swapaxes(0, 1):
        gates = frame @ kernel[:3] + hidden @ kernel[3:] + bias
        i, f, g, o = np.split(gates, 4, axis=-1)
        cell = cell / (1 + np.exp(-f)) + np.tanh(g) / (1 + np.exp(-i))
        hidden = np.tanh(cell) / (1 + np.exp(-o))
        history.append(hidden)
    return {"h": hidden, "c": cell, "history": np.stack(history, axis=1)}


@pytest.mark.parametrize("full", [False, True])
def test_long_custom_lstm_has_a_fixed_workspace(tmp_path: Path, full: bool) -> None:
    short = compile_onnx(_lstm(10, full), tmp_path / "short")
    long = compile_onnx(_lstm(1_000, full), tmp_path / "long")
    assert short.report["memory"] == long.report["memory"]
    assert long.header_path.stat().st_size < 2 * short.header_path.stat().st_size
    inputs = _lstm_inputs(1_000)
    expected = _unroll_lstm(**inputs)
    actual = long.load().run(inputs)
    assert set(actual) == ({"h", "c", "history"} if full else {"h", "c"})
    for name in actual:
        np.testing.assert_allclose(actual[name], expected[name], rtol=1e-5, atol=1e-6)


def test_lstm_streaming_two_unequal_chunks(tmp_path: Path) -> None:
    artifact = compile_onnx(_lstm("steps", True), tmp_path, runtime_dims={"steps": 23})
    native = artifact.load()
    inputs = _lstm_inputs(23)
    original = {key: value.copy() for key, value in inputs.items()}
    whole = native.run(inputs)
    first = native.run({**inputs, "x": inputs["x"][:, :7]})
    last = native.run(
        x=inputs["x"][:, 7:], h0=first["h"], c0=first["c"], offset=inputs["offset"]
    )
    for name in ("h", "c"):
        np.testing.assert_array_equal(last[name], whole[name])
    np.testing.assert_array_equal(
        np.concatenate([first["history"], last["history"]], axis=1), whole["history"]
    )
    for name, value in _unroll_lstm(**inputs).items():
        np.testing.assert_allclose(whole[name], value, rtol=1e-5, atol=1e-6)
    for name, value in original.items():
        np.testing.assert_array_equal(inputs[name], value)
    with pytest.raises(HarnessError):
        native.run(_lstm_inputs(24))


def _ssm(length: int | str, full: bool) -> ModelProto:
    op = helper.make_node
    update = helper.make_graph(
        [
            op("MatMul", ["state", "transition"], ["prior"]),
            op("MatMul", ["sample", "projection"], ["step"]),
            op("Add", ["prior", "step"], ["predicted"]),
            op("Add", ["predicted", "drive"], ["moved"]),
        ],
        "advance",
        [],
        [_tensor("moved", 2, 4)],
    )
    skip = helper.make_graph(
        [op("Identity", ["state"], ["held"])], "hold", [], [_tensor("held", 2, 4)]
    )
    body = helper.make_graph(
        [op("If", ["active"], ["next_state"], then_branch=update, else_branch=skip)],
        "conditional_state",
        [
            _tensor("state", 2, 4),
            _tensor("sample", 2, 3),
            _tensor("drive", 2, 4),
            helper.make_tensor_value_info("active", T.BOOL, []),
        ],
        [_tensor("next_state", 2, 4)],
    )
    outputs = [_tensor("final", 2, 4)]
    if full:
        body.node.extend(
            [
                op("MatMul", ["next_state", "readout"], ["frame"]),
                op("Sub", ["next_state", "state"], ["change"]),
            ]
        )
        body.output.extend([_tensor("frame", 2, 3), _tensor("change", 2, 4)])
        outputs.extend([_tensor("y", 2, length, 3), _tensor("changes", 2, 4, length)])
    scan = op(
        "Scan",
        ["seed", "series", "u", "use"],
        [out.name for out in outputs],
        num_scan_inputs=3,
        scan_input_axes=[-1, 0, 0],
        scan_input_directions=[1, 0, 0],
        body=body,
    )
    if full:
        scan.attribute.extend(
            [
                helper.make_attribute("scan_output_axes", [1, -1]),
                helper.make_attribute("scan_output_directions", [1, 0]),
            ]
        )
    weights = [
        numpy_helper.from_array(_weights(270, (4, 4)), "transition"),
        numpy_helper.from_array(_weights(974, (3, 4)), "projection"),
    ]
    if full:
        weights.append(numpy_helper.from_array(_weights(444, (4, 3)), "readout"))
    return helper.make_model_gen_version(
        helper.make_graph(
            [scan],
            "state_space",
            [
                _tensor("seed", 2, 4),
                _tensor("series", 2, 3, length),
                _tensor("u", length, 2, 4),
                helper.make_tensor_value_info("use", T.BOOL, [length]),
            ],
            outputs,
            initializer=weights,
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


def _ssm_inputs(length: int) -> dict[str, NDArray[np.float32] | NDArray[np.bool_]]:
    return {
        "seed": _weights(981, (2, 4)),
        "series": _weights(472, (2, 3, length)),
        "u": _weights(11, (length, 2, 4)),
        "use": np.arange(length) % 4 != 2,
    }


@pytest.mark.parametrize("full", [False, True])
def test_conditional_state_space_with_reversed_observations(
    tmp_path: Path, full: bool
) -> None:
    artifact = compile_onnx(_ssm("steps", full), tmp_path, runtime_dims={"steps": 17})
    native = artifact.load()
    transition = _weights(270, (4, 4))
    projection = _weights(974, (3, 4))
    readout = _weights(444, (4, 3))
    for length in (17, 1, 6, 15, 2):
        inputs = _ssm_inputs(length)
        state = inputs["seed"]
        frames, changes = [], []
        for t in range(length):
            previous = state
            if inputs["use"][t]:
                sample = inputs["series"][:, :, -1 - t]
                state = state @ transition + sample @ projection + inputs["u"][t]
            frames.append(state @ readout)
            changes.append(state - previous)
        expected = {"final": state}
        if full:
            expected.update(
                y=np.stack(frames[::-1], axis=1), changes=np.stack(changes, axis=-1)
            )
        actual = native.run(inputs)
        assert set(actual) == set(expected)
        for name, value in expected.items():
            np.testing.assert_allclose(actual[name], value, rtol=1e-5, atol=1e-6)
    with pytest.raises(HarnessError):
        native.run({**inputs, "u": _weights(11, (1, 2, 4))})
