import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto as T, defs, helper, numpy_helper

from fnnx.extras.compilers.c import CompileError, compile_onnx, harness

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
    attributes: dict[str, int] | None = None,
) -> ModelProto:
    inputs = ["q", "k", "v", "mask"]
    outputs = ["y", "", "", "scores"]
    if "past_k" in feeds:
        inputs.extend(["past_k", "past_v"])
        outputs[1:3] = ["present_k", "present_v"]
    if "lengths" in feeds:
        inputs.extend(["", "", "lengths"])
    node = helper.make_node(
        "Attention",
        inputs,
        outputs,
        is_causal=int(causal),
        qk_matmul_output_mode=mode,
    )
    for name, value in (attributes or {}).items():
        node.attribute.append(helper.make_attribute(name, value))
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
        [helper.make_empty_tensor_value_info(name) for name in outputs if name],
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


requires_attention25 = pytest.mark.skipif(
    defs.get_schema("Attention", 25).since_version != 25,
    reason="installed ONNX does not define Attention-25",
)


@requires_attention25
@pytest.mark.parametrize("cache", ["internal", "external", "absent"])
@pytest.mark.parametrize(
    "left,right,causal",
    [(2, 1, False), (0, 0, False), (-1, 2, True), (2**63 - 1, -1, False)],
)
def test_sliding_attention_windows(
    tmp_path: Path, cache: str, left: int, right: int, causal: bool
) -> None:
    rng = np.random.default_rng(4332)
    q = rng.normal(size=(2, 2, 4, 3))
    k = rng.normal(size=(2, 1, 7, 3))
    v = rng.normal(size=(2, 1, 7, 5))
    mask = rng.uniform(-0.2, 0.2, size=(2, 4, 7))
    mask[:, :, 3] = -np.inf
    valid = [7, 7]
    offsets = [0, 0]
    feeds = {"q": q, "k": k, "v": v, "mask": mask}
    if cache == "external":
        valid = [2, 6]
        offsets = [length - q.shape[2] for length in valid]
        feeds["lengths"] = np.asarray(valid, dtype=np.int64)
    elif cache == "internal":
        offsets = [3, 3]
        feeds.update(
            past_k=k[:, :, :3], past_v=v[:, :, :3], k=k[:, :, 3:], v=v[:, :, 3:]
        )
    model = _model(
        feeds,
        25,
        3,
        causal=causal,
        attributes={"left_window_size": left, "right_window_size": right},
    )
    artifact = compile_onnx(model, tmp_path)
    assert artifact.report["memory"]["arena_bytes"] == 7 * np.dtype(np.float64).itemsize
    result = artifact.load().run(feeds)
    if cache == "internal":
        np.testing.assert_array_equal(result["present_k"], k)
        np.testing.assert_array_equal(result["present_v"], v)
    for batch, head, row in np.ndindex(2, 2, 4):
        position = row + offsets[batch]
        allowed = [
            j
            for j in range(valid[batch])
            if (left < 0 or position - left <= j)
            and (right < 0 or position + right >= j)
            and (not causal or j <= position)
            and np.isfinite(mask[head, row, j])
        ]
        probabilities = np.zeros(7)
        if allowed:
            logits = (
                k[batch, 0, allowed] @ q[batch, head, row] / np.sqrt(3)
                + mask[head, row, allowed]
            )
            probabilities[allowed] = np.exp(logits) / np.exp(logits).sum()
        np.testing.assert_allclose(
            result["scores"][batch, head, row], probabilities, rtol=1e-12
        )
        np.testing.assert_allclose(
            result["y"][batch, head, row], probabilities @ v[batch, 0], rtol=1e-12
        )


@requires_attention25
@pytest.mark.parametrize("precision", [None, T.FLOAT16, T.FLOAT, T.DOUBLE])
def test_attention25_softmax_precision_casts_before_value_product(
    tmp_path: Path,
    precision: int | None,
) -> None:
    rng = np.random.default_rng(901)
    q = rng.normal(size=(1, 1, 3, 6)).astype(np.float16)
    k = rng.normal(size=(1, 1, 5, 6)).astype(np.float16)
    v = rng.normal(size=(1, 1, 5, 3)).astype(np.float16)
    mask = np.array([True, False, True, True, True])
    feeds = {"q": q, "k": k, "v": v, "mask": mask}
    model = _model(
        feeds,
        25,
        3,
        causal=False,
        attributes=None if precision is None else {"softmax_precision": precision},
    )
    result = compile_onnx(model, tmp_path).load().run(feeds)
    factor = np.float16(6**-0.25)
    scores = (q * factor) @ (k * factor).swapaxes(-2, -1)
    dtype = helper.tensor_dtype_to_np_dtype(precision or T.FLOAT16)
    scores = np.where(mask, scores, -np.inf).astype(dtype)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs = (weights / weights.sum(axis=-1, keepdims=True)).astype(np.float16)
    np.testing.assert_array_equal(result["scores"], probs)
    np.testing.assert_array_equal(result["y"], probs @ v)


@requires_attention25
@pytest.mark.parametrize(
    "opset,attr,value",
    [
        (24, "left_window_size", 0),
        (25, "left_window_size", -2),
        (25, "right_window_size", -2),
        (25, "q_num_heads", 1),
        (25, "kv_num_heads", 1),
    ],
)
def test_invalid_attention_window_and_layout(
    tmp_path: Path, opset: int, attr: str, value: int
) -> None:
    feeds = {name: np.zeros((1, 1, 3, 2), dtype=np.float32) for name in ("q", "k", "v")}
    feeds["mask"] = np.ones((3, 3), dtype=bool)
    model = _model(feeds, opset, 3, causal=False, attributes={attr: value})
    with pytest.raises(CompileError, match=attr):
        compile_onnx(model, tmp_path)
