from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import TensorProto as T, defs, helper

from fnnx.extras.compilers.c import HarnessError, compile_onnx

_TYPES = [
    pytest.param(18, T.FLOAT16),
    pytest.param(
        28,
        T.BFLOAT16,
        marks=pytest.mark.skipif(
            defs.onnx_opset_version() < 28, reason="ONNX opset 28 required"
        ),
    ),
]


def _run(
    path: Path,
    version: int,
    dtype: int,
    op: str,
    inputs: dict[str, np.ndarray],
    shape: list[int | None],
    **kwargs: Any,
) -> np.ndarray:
    tensor = helper.make_tensor_value_info
    graph = helper.make_graph(
        [helper.make_node(op, list(inputs), ["y"], **kwargs)],
        "compact",
        [
            tensor(name, helper.np_dtype_to_tensor_dtype(value.dtype), value.shape)
            for name, value in inputs.items()
        ],
        [tensor("y", dtype, shape)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", version)])
    return compile_onnx(model, path).load().run(inputs)["y"]


@pytest.mark.parametrize(("version", "dtype"), _TYPES)
def test_unique_uses_numeric_order_and_preserves_signed_zero(
    tmp_path: Path, version: int, dtype: int
) -> None:
    dt = helper.tensor_dtype_to_np_dtype(dtype)
    x = np.array([-2, 1, -8, -2, -0.0, 0.0, np.inf, np.nan, -np.inf, np.nan], dt)
    out = _run(tmp_path, version, dtype, "Unique", {"x": x}, [None], sorted=1)
    assert out.dtype == x.dtype
    np.testing.assert_array_equal(
        out.astype(float), [-np.inf, -8, -2, -0.0, 1, np.inf, np.nan]
    )
    assert np.signbit(out[3])


@pytest.mark.parametrize(("version", "dtype"), _TYPES)
def test_einsum_accumulates_decoded_values_and_rounds_once(
    tmp_path: Path, version: int, dtype: int
) -> None:
    dt = helper.tensor_dtype_to_np_dtype(dtype)
    x = np.array([[8192, 0.5, -8192], [1.5, -3.0, 0.125]], dt)
    y = np.array([[1.0, -2.0], [1.0, 4.0], [1.0, -2.0]], dt)
    out = _run(
        tmp_path,
        version,
        dtype,
        "Einsum",
        {"x": x, "w": y},
        [2, 2],
        equation="ij,jk->ik",
    )
    expected = (x.astype(np.float32) @ y.astype(np.float32)).astype(dt)
    np.testing.assert_array_equal(out.view(np.uint16), expected.view(np.uint16))
    trace = _run(tmp_path, version, dtype, "Einsum", {"w": y}, [2], equation="ki->i")
    np.testing.assert_array_equal(trace.astype(float), y.astype(float).sum(axis=0))


@pytest.mark.parametrize(("version", "dtype"), _TYPES)
def test_selections_copy_storage_bits_and_validate_lengths(
    tmp_path: Path, version: int, dtype: int
) -> None:
    dt = helper.tensor_dtype_to_np_dtype(dtype)
    x = np.array([[1.0, np.nan, -0.0], [-5.0, -np.inf, 2.0]], dt)
    condition = np.array([True, False, True])
    out = _run(
        tmp_path,
        version,
        dtype,
        "Compress",
        {"x": x, "mask": condition},
        [2, None],
        axis=1,
    )
    np.testing.assert_array_equal(out.view(np.uint16), x[:, ::2].view(np.uint16))
    lengths = np.array([3, 0 if version >= 28 else 1], np.int64)
    feeds = {"x": x, "lengths": lengths}
    rev = _run(
        tmp_path,
        version,
        dtype,
        "ReverseSequence",
        feeds,
        [2, 3],
        time_axis=1,
        batch_axis=0,
    )
    expected = np.stack([x[0, ::-1], x[1]])
    np.testing.assert_array_equal(rev.view(np.uint16), expected.view(np.uint16))
    for invalid in (-1, 4, 2**32 + 1):
        lengths[0] = invalid
        with pytest.raises(HarnessError, match="status 1"):
            _run(
                tmp_path,
                version,
                dtype,
                "ReverseSequence",
                feeds,
                [2, 3],
                time_axis=1,
                batch_axis=0,
            )


@pytest.mark.parametrize(
    "equation", ["i1,j->ij", "i,j->i1", "i->i->i", "i..->i", "i...j...->i"]
)
def test_malformed_einsum_rejected_before_shape_inference(equation: str) -> None:
    from fnnx.extras.compilers.c import CompileError
    from fnnx.extras.compilers.c.onnx.loader import load_model

    node = helper.make_node(
        "Einsum", ["x", "y"], ["z"], equation=equation, name="contract"
    )
    body = helper.make_graph([node], "body", [], [])
    branch = helper.make_node(
        "If", ["condition"], ["out"], then_branch=body, else_branch=body
    )
    model = helper.make_model(helper.make_graph([branch], "outer", [], []))
    with pytest.raises(CompileError, match="contract"):
        load_model(model)


@pytest.mark.skipif(
    defs.onnx_opset_version() < 28, reason="SpaceToDepth with mode needs opset 28"
)
@pytest.mark.parametrize("mode", ["DCR", "CRD"])
def test_block_shuffle_half_round_trip(tmp_path: Path, mode: str) -> None:
    from fnnx.extras.compilers.c import CompileError

    dtype = helper.tensor_dtype_to_np_dtype(T.BFLOAT16)
    values = np.arange(108, dtype=np.float32).reshape(1, 2, 6, 9).astype(dtype)
    shape: list[int | None] = [1, 18, 2, 3]
    attrs = {"blocksize": 3, "mode": mode}
    packed = _run(
        tmp_path, 28, T.BFLOAT16, "SpaceToDepth", {"x": values}, shape, **attrs
    )
    expected = values[0, :, ::3, ::3].copy()
    np.testing.assert_array_equal(packed[0, :: 9 if mode == "CRD" else 1][:2], expected)
    unpacked = _run(
        tmp_path,
        28,
        T.BFLOAT16,
        "DepthToSpace",
        {"x": packed},
        list(values.shape),
        **attrs,
    )
    np.testing.assert_array_equal(unpacked.view(np.uint16), values.view(np.uint16))
    with pytest.raises(CompileError, match="mode"):
        _run(
            tmp_path,
            28,
            T.BFLOAT16,
            "SpaceToDepth",
            {"x": values},
            shape,
            blocksize=3,
            mode="bad",
        )


def test_circular_scatter_keeps_all_heads_and_samples_distinct(tmp_path: Path) -> None:
    cache = np.full((4, 5, 3, 2), -1, np.float32)
    update = np.arange(80, dtype=np.float32).reshape(4, 5, 2, 2)
    offsets = np.array([-(2**63), -5, 2, 2**63 - 1], dtype=np.int64)
    feeds: dict[str, np.ndarray] = {
        "cache": cache,
        "update": update,
        "offsets": offsets,
    }
    result = _run(
        tmp_path,
        24,
        T.FLOAT,
        "TensorScatter",
        feeds,
        list(cache.shape),
        mode="circular",
    )
    expected = cache.copy()
    for i, index in enumerate(offsets):
        for j in range(2):
            expected[i, :, (int(index) + j) % 3] = update[i, :, j]
    np.testing.assert_array_equal(result, expected)
    with pytest.raises(HarnessError, match="status 1"):
        _run(
            tmp_path,
            24,
            T.FLOAT,
            "TensorScatter",
            feeds,
            list(cache.shape),
            mode="linear",
        )
