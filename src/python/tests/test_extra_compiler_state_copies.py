"""Private state copies can use the same buffers as an unwrapped recurrence."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import GraphProto, ModelProto, helper
from onnx import TensorProto as T

from fnnx.extras.compilers.c import compile_onnx


def _recurrence(
    kind: str,
    *,
    length: int | str = 5,
    copy: str | None = None,
    dtype: int = T.FLOAT,
    share: str | None = None,
    replace: bool = False,
) -> ModelProto:
    op = helper.make_node
    v = helper.make_tensor_value_info
    inputs = [v("initial", dtype, [3, 7])]
    outputs = [v("result", dtype, [3, 7])]
    source, end = ("private", "last") if copy else ("initial", "result")
    step_inputs = [v("state", T.FLOAT, [3, 7])]
    step_outputs = [v("updated", T.FLOAT, [3, 7])]
    if kind == "Scan":
        inputs.append(v("frames", T.FLOAT, [length, 3, 7]))
        step_inputs.append(v("vector", T.FLOAT, [3, 7]))
        params = ["frames"]
        step = [
            op("Identity", ["vector"], ["updated"])
            if replace
            else op("Add", ["state", "vector"], ["updated"])
        ]
    else:
        inputs.extend(
            [
                v("limit", T.INT64, []),
                v("enabled", T.BOOL, []),
                v("delta", T.FLOAT, [3, 7]),
            ]
        )
        step_inputs[:0] = [v("index", T.INT64, []), v("active", T.BOOL, [])]
        step_outputs.insert(0, v("again", T.BOOL, []))
        params = ["limit", "enabled"]
        step = [
            op("Identity", ["active"], ["again"]),
            op("Add", ["state", "delta"], ["updated"]),
        ]
    body = helper.make_graph(step, "step", step_inputs, step_outputs)
    flow = (
        op("Scan", [source, *params], [end], body=body, num_scan_inputs=1)
        if kind == "Scan"
        else op("Loop", [*params, source], [end], body=body)
    )
    nodes = [flow]
    if copy:
        if copy == "Identity":
            nodes.insert(0, op("Identity", ["initial"], [source]))
            nodes.append(op("Identity", [end], ["result"]))
        else:
            nodes.insert(0, op("Cast", ["initial"], [source], to=T.FLOAT))
            nodes.append(op("CastLike", [end, "initial"], ["result"]))
    if share == "exposed":
        outputs.extend([v(source, T.FLOAT, [3, 7]), v(end, T.FLOAT, [3, 7])])
    elif share == "captured":

        def branch(name: str, operation: str) -> GraphProto:
            return helper.make_graph(
                [op(operation, [end, source], [name])],
                name,
                [],
                [v(name, T.FLOAT, [3, 7])],
            )

        inputs.append(v("choice", T.BOOL, []))
        nodes.append(
            op(
                "If",
                ["choice"],
                ["other"],
                then_branch=branch("total", "Add"),
                else_branch=branch("diff", "Sub"),
            )
        )
        outputs.append(v("other", T.FLOAT, [3, 7]))
    elif share == "extra":
        nodes.append(op("Sub", [end, source], ["other"]))
        outputs.append(v("other", T.FLOAT, [3, 7]))
    return helper.make_model_gen_version(
        helper.make_graph(nodes, "coupled", inputs, outputs),
        opset_imports=[helper.make_opsetid("", 18)],
    )


@pytest.mark.parametrize("kind", ["Scan", "Loop"])
@pytest.mark.parametrize("copy", ["Cast", "Identity"])
def test_state_only_uses_the_unwrapped_workspace(
    tmp_path: Path, kind: str, copy: str
) -> None:
    baseline = compile_onnx(_recurrence(kind), tmp_path / "base")
    forwarded = compile_onnx(_recurrence(kind, copy=copy), tmp_path / "alias")
    assert forwarded.report["memory"] == baseline.report["memory"]
    native = forwarded.load()
    start = np.arange(21, dtype=np.float32).reshape(3, 7)
    for count, enabled in ((5, True), (2, True), (0, True), (4, False)):
        initial = start.copy()
        delta = initial - 5
        if kind == "Scan":
            frames = np.stack([delta + i for i in range(5)])
            result = native.run(initial=initial, frames=frames)
            expected = start + frames.sum(0)
        else:
            result = native.run(
                initial=initial,
                limit=np.array(count, dtype=np.int64),
                enabled=np.array(enabled),
                delta=delta,
            )
            expected = start + (count if enabled else 0) * delta
        np.testing.assert_array_equal(result["result"], expected)
        np.testing.assert_array_equal(initial, start)


@pytest.mark.parametrize("share", ["exposed", "captured", "extra"])
def test_shared_and_escaping_state_values_keep_their_contents(
    tmp_path: Path, share: str
) -> None:
    artifact = compile_onnx(_recurrence("Scan", copy="Cast", share=share), tmp_path)
    native = artifact.load()
    initial = np.full((3, 7), 7, dtype=np.float32)
    frames = np.full((5, 3, 7), 2, dtype=np.float32)
    for choice in (True, False):
        kwargs = {"choice": np.array(choice)} if share == "captured" else {}
        out = native.run({"initial": initial, "frames": frames, **kwargs})
        np.testing.assert_array_equal(out["result"], initial + 10)
        if share == "exposed":
            np.testing.assert_array_equal(out["last"], initial + 10)
            np.testing.assert_array_equal(out["private"], initial)
        else:
            np.testing.assert_array_equal(
                out["other"], 24 if share == "captured" and choice else 10
            )


def test_converting_scan_states_preserve_both_casts(tmp_path: Path) -> None:
    native = compile_onnx(
        _recurrence("Scan", copy="Cast", dtype=T.INT32), tmp_path
    ).load()
    initial = np.arange(21, dtype=np.int32).reshape(3, 7)
    frames = np.full((5, 3, 7), 0.75, dtype=np.float32)
    np.testing.assert_array_equal(
        native.run(initial=initial, frames=frames)["result"], initial + 3, strict=True
    )


@pytest.mark.parametrize("length", [0, 1])
def test_scan_copy_with_unused_initial_value(tmp_path: Path, length: int) -> None:
    native = compile_onnx(
        _recurrence("Scan", length=length, copy="Cast", replace=True), tmp_path
    ).load()
    initial = np.arange(21, dtype=np.float32).reshape(3, 7)
    frames = np.full((length, 3, 7), 3, dtype=np.float32)
    np.testing.assert_array_equal(
        native.run(initial=initial, frames=frames)["result"],
        frames[0] if length else initial,
    )


def test_runtime_inputs_keep_their_own_checked_time_axis(tmp_path: Path) -> None:
    artifact = compile_onnx(
        _recurrence("Scan", length="steps", copy="Cast"),
        tmp_path,
        runtime_dims={"steps": 5},
    )
    native = artifact.load()
    initial = np.full((3, 7), 7, dtype=np.float32)
    for count in (5, 1, 3):
        frames = np.full((count, 3, 7), 2, dtype=np.float32)
        np.testing.assert_array_equal(
            native.run(initial=initial, frames=frames)["result"], initial + 2 * count
        )
