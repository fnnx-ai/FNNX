import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx, harness

pytestmark = pytest.mark.skipif(
    not any(shutil.which(name) for name in harness.COMPILER_CANDIDATES),
    reason="no system C compiler available",
)


def _model(
    feeds: dict[str, np.ndarray[Any, Any]],
    opset: int,
    mode: int,
    *,
    causal: bool,
    constant: bool = False,
) -> ModelProto:
    inputs = ["q", "k", "v", "mask"]
    if "lengths" in feeds:
        inputs.extend(["", "", "lengths"])
    node = helper.make_node(
        "Attention",
        inputs,
        ["y", "", "", "scores"],
        is_causal=int(causal),
        qk_matmul_output_mode=mode,
    )
    graph = helper.make_graph(
        [node],
        "masked_attention",
        []
        if constant
        else [
            helper.make_tensor_value_info(
                name, helper.np_dtype_to_tensor_dtype(value.dtype), value.shape
            )
            for name, value in feeds.items()
        ],
        [helper.make_empty_tensor_value_info(name) for name in ("y", "scores")],
        initializer=[
            numpy_helper.from_array(value, name) for name, value in feeds.items()
        ]
        if constant
        else [],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


@pytest.mark.parametrize("opset", [23, 24])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("constant", [True, False])
def test_masked_rows_zero_even_with_infinite_dot_products(
    tmp_path: Path, opset: int, causal: bool, constant: bool
) -> None:
    feeds = {
        "q": np.array([[[[np.inf], [0]]]], dtype=np.float32),
        "k": np.ones((1, 1, 3, 1), dtype=np.float32),
        "v": np.array([[[[2], [6], [16]]]], dtype=np.float32),
        "mask": np.array([[False, False, False], [True, True, True]]),
    }
    model = _model(feeds, opset, 3, causal=causal, constant=constant)
    result = compile_onnx(model, tmp_path).load().run({} if constant else feeds)
    np.testing.assert_array_equal(result["y"].reshape(-1), [0, 4 if causal else 8])
    second = [0.5, 0.5, 0] if causal else [1 / 3] * 3
    np.testing.assert_array_equal(
        result["scores"].reshape(2, 3), np.array([[0, 0, 0], second], dtype=np.float32)
    )


@pytest.mark.parametrize("mode", [2, 3])
@pytest.mark.parametrize("mask_rank", [1, 2, 4])
def test_external_cache_composes_per_batch_frontier_with_broadcast_mask(
    tmp_path: Path, mode: int, mask_rank: int
) -> None:
    lengths = np.array([0, 2, 4, 6], dtype=np.int64)
    values = np.arange(4 * 6 * 2, dtype=np.float32).reshape(4, 1, 6, 2)
    mask = np.array([True, False, True, True, False, True])
    feeds = {
        "q": np.zeros((4, 3, 4, 5), dtype=np.float32),
        "k": np.ones((4, 1, 6, 5), dtype=np.float32),
        "v": values,
        "mask": mask.reshape((1,) * (mask_rank - 1) + (6,)),
        "lengths": lengths,
    }
    result = (
        compile_onnx(_model(feeds, 24, mode, causal=True), tmp_path).load().run(feeds)
    )
    for batch, length in enumerate(lengths):
        for row in range(4):
            valid = mask & (np.arange(6) <= row + length - 4)
            expected = (
                values[batch, 0, valid].mean(axis=0) if valid.any() else np.zeros(2)
            )
            scores = (
                np.where(valid, 0, -np.inf)
                if mode == 2
                else valid / max(1, valid.sum())
            )
            for head in range(3):
                np.testing.assert_allclose(result["y"][batch, head, row], expected)
                np.testing.assert_array_equal(
                    result["scores"][batch, head, row], scores.astype(np.float32)
                )
