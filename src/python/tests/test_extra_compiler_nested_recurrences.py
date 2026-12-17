"""A Scan with per-frame Loop counts, mixed states and outer captures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto as T, helper

from fnnx.extras.compilers.c import compile_onnx


def _nested(batch: int | str, length: int | str) -> ModelProto:
    v = helper.make_tensor_value_info
    op = helper.make_node
    state: list[int | str] = [2, batch, 3]
    mask: list[int | str] = [batch, 1]
    loop = helper.make_graph(
        [
            op("Identity", ["active"], ["again"]),
            op("Add", ["acc", "step"], ["partial"]),
            op("Add", ["partial", "offset"], ["updated"]),
        ],
        "integrate",
        [v("index", T.INT64, []), v("active", T.BOOL, []), v("acc", T.FLOAT, state)],
        [v("again", T.BOOL, []), v("updated", T.FLOAT, state)],
    )
    body = helper.make_graph(
        [
            op("Neg", ["frame"], ["backwards"]),
            op("Where", ["direction", "frame", "backwards"], ["step"]),
            op("Loop", ["repeat", "", "old"], ["new"], body=loop),
            op("Add", ["count", "repeat"], ["total"]),
            op("Xor", ["direction", "flip"], ["next_direction"]),
            op("Sub", ["new", "old"], ["delta"]),
        ],
        "scan_step",
        [
            v("old", T.FLOAT, state),
            v("count", T.INT64, []),
            v("direction", T.BOOL, mask),
            v("frame", T.FLOAT, state),
            v("repeat", T.INT64, []),
            v("flip", T.BOOL, mask),
        ],
        [
            v("new", T.FLOAT, state),
            v("total", T.INT64, []),
            v("next_direction", T.BOOL, mask),
            v("delta", T.FLOAT, state),
        ],
    )
    graph = helper.make_graph(
        [
            op("Neg", ["bias"], ["offset"]),
            op(
                "Scan",
                ["start", "initial", "forward", "frames", "repeats", "flips"],
                ["last", "ticks", "mask", "changes"],
                body=body,
                num_scan_inputs=3,
                scan_input_axes=[-2, 0, 1],
                scan_input_directions=[1, 0, 0],
                scan_output_axes=[-1],
                scan_output_directions=[1],
            ),
            op("Sub", ["last", "offset"], ["result"]),
        ],
        "nested",
        [
            v("start", T.FLOAT, state),
            v("initial", T.INT64, []),
            v("forward", T.BOOL, mask),
            v("frames", T.FLOAT, [2, batch, length, 3]),
            v("repeats", T.INT64, [length]),
            v("flips", T.BOOL, [batch, length, 1]),
            v("bias", T.FLOAT, [batch, 3]),
        ],
        [
            v("result", T.FLOAT, state),
            v("ticks", T.INT64, []),
            v("mask", T.BOOL, mask),
            v("changes", T.FLOAT, [*state, length]),
        ],
    )
    return helper.make_model_gen_version(
        graph, opset_imports=[helper.make_opsetid("", 18)]
    )


@pytest.mark.parametrize(
    "dynamic,batch,length", [(True, 4, 7), (False, 0, 3), (False, 3, 0)]
)
def test_nested_loop_with_mixed_scan_states(
    tmp_path: Path, dynamic: bool, batch: int, length: int
) -> None:
    model = _nested("batch", "time") if dynamic else _nested(batch, length)
    dims = {"batch": batch, "time": length} if dynamic else None
    native = compile_onnx(model, tmp_path, runtime_dims=dims).load()
    rng = np.random.default_rng(411)
    for b, n in (
        [(batch, length), (1, 3), (3, 1), (2, 5)] if dynamic else [(batch, length)]
    ):
        start = rng.integers(-4, 5, (2, b, 3)).astype(np.float32)
        frames = rng.integers(-4, 5, (2, b, n, 3)).astype(np.float32)
        bias = rng.integers(-2, 3, (b, 3)).astype(np.float32)
        repeats = np.arange(n, dtype=np.int64) % 4
        flips = rng.integers(0, 2, (b, n, 1)).astype(np.bool_)
        forward = rng.integers(0, 2, (b, 1)).astype(np.bool_)
        direction = forward
        result = start
        changes = np.empty((2, b, 3, n), dtype=np.float32)
        for t, repeat in enumerate(repeats):
            frame = frames[:, :, -1 - t]
            increment = np.where(direction, frame, -frame) - bias
            delta = increment * np.float32(repeat)
            changes[..., -1 - t] = delta
            result = result + delta
            direction = direction ^ flips[:, t]
        actual = native.run(
            start=start,
            initial=np.array(11, dtype=np.int64),
            forward=forward,
            frames=frames,
            repeats=repeats,
            flips=flips,
            bias=bias,
        )
        np.testing.assert_array_equal(actual["result"], result + bias, strict=True)
        np.testing.assert_array_equal(actual["ticks"], repeats.sum() + 11, strict=True)
        np.testing.assert_array_equal(actual["mask"], direction, strict=True)
        np.testing.assert_array_equal(actual["changes"], changes, strict=True)
