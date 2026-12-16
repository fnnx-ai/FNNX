"""Reversed, coupled recurrences with the legacy batch-major Scan layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto as T, helper

from fnnx.extras.compilers.c import compile_onnx


def _legacy(batch: int | str, length: int | str) -> ModelProto:
    v = helper.make_tensor_value_info
    op = helper.make_node
    body = helper.make_graph(
        [
            op("Add", ["frame", "offset"], ["step"]),
            op("Add", ["right", "step"], ["new_left"]),
            op("Sub", ["left", "step"], ["new_right"]),
            op("Add", ["counter", "ticks"], ["total"]),
            op("Sub", ["new_left", "left"], ["change"]),
        ],
        "swap",
        [
            v("left", T.FLOAT, [2, 3]),
            v("right", T.FLOAT, [2, 3]),
            v("counter", T.INT64, []),
            v("frame", T.FLOAT, [2, 3]),
            v("ticks", T.INT64, []),
        ],
        [
            v("new_left", T.FLOAT, [2, 3]),
            v("new_right", T.FLOAT, [2, 3]),
            v("total", T.INT64, []),
            v("change", T.FLOAT, [2, 3]),
        ],
    )
    graph = helper.make_graph(
        [
            op("Neg", ["bias"], ["offset"]),
            op(
                "Scan",
                ["", "a", "b", "initial", "frames", "clock"],
                ["p", "q", "counts", "deltas"],
                body=body,
                num_scan_inputs=2,
                directions=[1, 0],
            ),
        ],
        "batched",
        [
            v("a", T.FLOAT, [batch, 2, 3]),
            v("b", T.FLOAT, [batch, 2, 3]),
            v("initial", T.INT64, [batch]),
            v("frames", T.FLOAT, [batch, length, 2, 3]),
            v("clock", T.INT64, [batch, length]),
            v("bias", T.FLOAT, [3]),
        ],
        [
            v("p", T.FLOAT, [batch, 2, 3]),
            v("q", T.FLOAT, [batch, 2, 3]),
            v("counts", T.INT64, [batch]),
            v("deltas", T.FLOAT, [batch, length, 2, 3]),
        ],
    )
    return helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 8)], ir_version=3
    )


_Array = NDArray[np.float32] | NDArray[np.int64]


def _swaps(
    batch: int, length: int, seed: int
) -> tuple[dict[str, _Array], dict[str, _Array]]:
    rng = np.random.default_rng(seed)
    left, right = rng.integers(-9, 10, (2, batch, 2, 3)).astype(np.float32)
    frames = rng.integers(-4, 5, (batch, length, 2, 3)).astype(np.float32)
    bias = rng.integers(-3, 4, 3).astype(np.float32)
    ticks = rng.integers(-7, 8, (batch, length), dtype=np.int64)
    initial = np.arange(batch, dtype=np.int64) + 2**36
    feeds: dict[str, _Array] = {
        "a": left,
        "b": right,
        "initial": initial,
        "frames": frames,
        "clock": ticks,
        "bias": bias,
    }
    deltas = np.empty_like(frames)
    for t in range(length):
        step = frames[:, -1 - t] - bias
        old = left
        left, right = right + step, left - step
        deltas[:, t] = left - old
    return feeds, {
        "p": left,
        "q": right,
        "counts": initial + ticks.sum(axis=1),
        "deltas": deltas,
    }


@pytest.mark.parametrize("batch,length", [(3, 1), (4, 9), (3, 1024)])
def test_batched_scan_preserves_each_coupled_state(
    tmp_path: Path, batch: int, length: int
) -> None:
    native = compile_onnx(_legacy(batch, length), tmp_path).load()
    for seed in (6203, 1951):
        inputs, expected = _swaps(batch, length, seed)
        actual = native.run(inputs)
        for name, output in expected.items():
            np.testing.assert_array_equal(actual[name], output, strict=True)
