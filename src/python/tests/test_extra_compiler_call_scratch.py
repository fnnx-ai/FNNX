from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, NodeProto, TensorProto as T, helper
from test_extra_compiler_bundle import _Node, _manifest_tensor, _spec, _write_bundle

from fnnx.extras.compilers.c import compile_bundle, compile_onnx
from fnnx.extras.compilers.c.bundle import _merged_buffers
from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.codegen import StaticBuffer

_GATES = {"RNN": 1, "GRU": 3, "LSTM": 4}


def _recurrent(op: str, batch: int | str) -> ModelProto:
    tensors: dict[str, list[str | int]] = {
        "x": [4, batch, 3],
        "W": [1, _GATES[op] * 5, 3],
        "R": [1, _GATES[op] * 5, 5],
        "state": [1, batch, 5],
        "proj": [5, 10],
    }
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    op, ["x", "W", "R", "", "", "state"], ["", "hidden"], hidden_size=5
                ),
                helper.make_node("MatMul", ["hidden", "proj"], ["scores"]),
                helper.make_node("Softmax", ["scores"], ["prob"], axis=-1),
            ],
            "classifier",
            [helper.make_tensor_value_info(k, T.FLOAT, v) for k, v in tensors.items()],
            [helper.make_tensor_value_info("prob", T.FLOAT, [1, batch, 10])],
        ),
        opset_imports=[helper.make_opsetid("", 22)],
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def _reference(op: str, values: dict[str, np.ndarray]) -> np.ndarray:
    hidden = values["state"][0]
    cell = np.zeros_like(hidden)
    recurrent = values["R"][0].T
    for sample in values["x"]:
        inputs = sample @ values["W"][0].T
        gates = inputs + hidden @ recurrent
        if op == "RNN":
            hidden = np.tanh(gates)
        elif op == "GRU":
            update, reset, _ = np.split(_sigmoid(gates), 3, axis=-1)
            candidate = np.tanh(inputs[:, 10:] + (reset * hidden) @ recurrent[:, 10:])
            hidden = update * hidden + (1 - update) * candidate
        else:
            i, o, f, c = np.split(gates, 4, axis=-1)
            cell = _sigmoid(f) * cell + _sigmoid(i) * np.tanh(c)
            hidden = _sigmoid(o) * np.tanh(cell)
    exp = np.exp(hidden[None] @ values["proj"])
    return exp / exp.sum(axis=-1, keepdims=True)


@pytest.mark.parametrize("op", _GATES)
@pytest.mark.parametrize("runtime", [False, True])
def test_projection_reuses_finished_gate_workspaces(
    tmp_path: Path, op: str, runtime: bool
) -> None:
    model = _recurrent(op, "batch" if runtime else 2)
    result = compile_onnx(
        model, tmp_path, runtime_dims={"batch": 4} if runtime else None
    )
    words = 12 if runtime else 8 if op == "LSTM" else 6
    assert result.report["memory"]["arena_bytes"] == words * 5 * 4
    assert result.report["memory_plan"]["saved_bytes"] > 0
    native = result.load()
    rng = np.random.default_rng(535)
    for batch in (4, 1, 2, 3, 4) if runtime else (2, 2):
        values = {
            desc.name: rng.uniform(
                -0.25,
                0.25,
                size=tuple(
                    batch if d.dim_param else d.dim_value
                    for d in desc.type.tensor_type.shape.dim
                ),
            ).astype(np.float32)
            for desc in model.graph.input
        }
        state = values["state"].copy()
        expected = _reference(op, values)
        actual = native.run(values)["prob"]
        np.testing.assert_array_equal(values["state"], state)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)


def _spectrum(source: str, target: str) -> list[NodeProto]:
    return [
        helper.make_node("DFT", [source], ["spectrum"], axis=1),
        helper.make_node("Transpose", ["spectrum"], ["planes"], perm=[0, 2, 1]),
        helper.make_node("Transpose", ["planes"], [target], perm=[0, 2, 1]),
    ]


def _fft(data: np.ndarray) -> np.ndarray:
    result = np.fft.fft(data[:, :, 0] + 1j * data[:, :, 1], axis=1)
    return np.stack((result.real, result.imag), axis=-1).astype(np.float32)


def test_dft_scratch_reserved_through_nested_calls(tmp_path: Path) -> None:
    tensor = helper.make_tensor_value_info
    shape = [1, 7, 2]
    then = helper.make_graph(
        _spectrum("state", "twice"), "spectrum", [], [tensor("twice", T.FLOAT, shape)]
    )
    otherwise = helper.make_graph(
        [helper.make_node("Identity", ["state"], ["skip"])],
        "skip",
        [],
        [tensor("skip", T.FLOAT, shape)],
    )
    step = helper.make_graph(
        [
            helper.make_node("Identity", ["active"], ["more"]),
            helper.make_node(
                "If", ["apply"], ["next"], then_branch=then, else_branch=otherwise
            ),
        ],
        "step",
        [
            tensor("i", T.INT64, []),
            tensor("active", T.BOOL, []),
            tensor("state", T.FLOAT, shape),
        ],
        [tensor("more", T.BOOL, []), tensor("next", T.FLOAT, shape)],
    )
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Loop", ["count", "", "x"], ["y"], body=step),
            ],
            "loop",
            [
                tensor("count", T.INT64, []),
                tensor("apply", T.BOOL, []),
                tensor("x", T.FLOAT, shape),
            ],
            [tensor("y", T.FLOAT, shape)],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    result = compile_onnx(model, tmp_path)
    assert result.report["memory_plan"]["saved_bytes"] == 14 * 4
    native = result.load()
    x = np.arange(14, dtype=np.float32).reshape(shape) / 14
    for count, apply in ((2, True), (1, False), (1, True), (0, True)):
        expected = x
        for _ in range(count if apply else 0):
            expected = _fft(expected)
        actual = native.run(x=x, count=np.array(count, np.int64), apply=np.array(apply))
        np.testing.assert_allclose(actual["y"], expected, atol=1e-6)


def _transform(shape: list[int | str]) -> ModelProto:
    tensor = helper.make_tensor_value_info
    return helper.make_model(
        helper.make_graph(
            _spectrum("x", "y"),
            "spectrum",
            [tensor("x", T.FLOAT, shape)],
            [tensor("y", T.FLOAT, shape)],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


def test_bounded_call_scratch_across_power_of_two_and_odd_lengths(
    tmp_path: Path,
) -> None:
    artifact = compile_onnx(
        _transform([1, "samples", 2]), tmp_path, runtime_dims={"samples": 9}
    )
    assert artifact.report["memory"]["arena_bytes"] == 2 * 9 * 2 * 4
    native = artifact.load()
    random = np.random.default_rng(907)
    for n in (9, 2, 7, 5, 4, 3, 6, 8, 1, 9):
        x = random.uniform(-0.2, 0.2, (1, n, 2)).astype(np.float32)
        np.testing.assert_allclose(native.run(x=x)["y"], _fft(x), atol=1e-6)


def test_pipeline_shared_work_arrays_do_not_overlap_live_edges(tmp_path: Path) -> None:
    shape = [1, 5, 2]
    model = _transform([1, 5, 2])
    spec = _spec(shape)
    nodes = [
        _Node(f"stage{i}", model, (f"v{i}",), (f"v{i + 1}",), (spec,), (spec,))
        for i in range(2)
    ]
    bundle = _write_bundle(
        tmp_path / "transform.fnnx",
        nodes,
        [_manifest_tensor("v0", shape)],
        [_manifest_tensor("v2", shape)],
    )
    result = compile_bundle(bundle, tmp_path / "out")
    native = result.load()
    for seed in range(3):
        data = np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
        np.testing.assert_allclose(
            native.run(v0=data)["v2"], _fft(_fft(data)), atol=1e-6
        )
        np.testing.assert_allclose(
            native.run_node("stage1", {"x": data})["y"], _fft(data), atol=1e-6
        )


def test_bundle_rejects_disagreement_about_private_storage() -> None:
    private = StaticBuffer("workspace", "workspace", T.FLOAT, (8,), None)
    with pytest.raises(CompileError, match="conflicting lifetimes"):
        _merged_buffers([[private], [replace(private, call_local=True)]])
