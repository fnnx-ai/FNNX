from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto as T, helper

from fnnx.extras.compilers.c import CompileError, compile_onnx
from fnnx.extras.compilers.c.errors import HarnessError


def _model(
    elem_type: int, length: int | None, *, version: int = 27, stash: int | None = None
) -> ModelProto:
    names = ["start", "limit", "delta"]
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("Range", names, ["y"], stash_type=stash)],
            "checked_range",
            [helper.make_tensor_value_info(name, elem_type, []) for name in names],
            [helper.make_tensor_value_info("y", elem_type, [length])],
        ),
        opset_imports=[helper.make_opsetid("", version)],
    )


@pytest.mark.parametrize(
    "elem_type", [T.INT16, T.INT32, T.INT64, T.FLOAT16, T.BFLOAT16, T.FLOAT, T.DOUBLE]
)
def test_range_requires_exact_count(elem_type: int, tmp_path: Path) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    native = compile_onnx(_model(elem_type, 4), tmp_path).load()
    for bounds in [(-5, 6, 3), (8, -4, -3), (0, 4, 1)]:
        actual = native.run(
            {
                name: np.asarray(value, dtype=dtype)
                for name, value in zip(("start", "limit", "delta"), bounds, strict=True)
            }
        )["y"]
        np.testing.assert_array_equal(actual, np.arange(*bounds).astype(dtype))
    for bounds in [(-5, 6, 2), (-5, 6, 4), (1, 1, 1), (3, -1, 1), (8, 4, 0)]:
        with pytest.raises(HarnessError, match="status 1"):
            native.run(
                {
                    name: np.asarray(value, dtype=dtype)
                    for name, value in zip(
                        ("start", "limit", "delta"), bounds, strict=True
                    )
                }
            )


@pytest.mark.parametrize("elem_type", [T.FLOAT16, T.BFLOAT16])
@pytest.mark.parametrize("stash", [T.FLOAT, T.DOUBLE])
def test_range_accumulates_outside_storage_precision(
    elem_type: int, stash: int, tmp_path: Path
) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    native = compile_onnx(_model(elem_type, 64, stash=stash), tmp_path).load()
    actual = native.run(
        start=np.array(4096, dtype),
        limit=np.array(4128, dtype),
        delta=np.array(0.5, dtype),
    )["y"]
    np.testing.assert_array_equal(actual, np.arange(4096, 4128, 0.5).astype(dtype))


def test_range_integer_span_avoids_signed_overflow(tmp_path: Path) -> None:
    native = compile_onnx(_model(T.INT64, 2), tmp_path).load()
    hi = np.array(2**63 - 1, np.int64)
    lo = np.array(-(2**63), np.int64)
    actual = native.run(start=hi, limit=lo, delta=lo)["y"]
    np.testing.assert_array_equal(actual, [hi, -1])
    with pytest.raises(HarnessError, match="status 1"):
        native.run(start=lo, limit=hi, delta=np.array(1, np.int64))


@pytest.mark.parametrize("elem_type", [T.INT32, T.FLOAT16, T.DOUBLE])
def test_range_checks_empty_output(elem_type: int, tmp_path: Path) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    native = compile_onnx(_model(elem_type, 0), tmp_path).load()
    one = np.array(1, dtype)
    zero = np.array(0, dtype)
    assert native.run(start=one, limit=zero, delta=one)["y"].shape == (0,)
    with pytest.raises(HarnessError, match="status 1"):
        native.run(start=zero, limit=one, delta=one)
    with pytest.raises(HarnessError, match="status 1"):
        native.run(start=one, limit=zero, delta=zero)


def test_range_rejects_nonfinite_and_excessive_count(tmp_path: Path) -> None:
    native = compile_onnx(_model(T.DOUBLE, 4), tmp_path).load()
    for delta in [np.nan, np.inf, -np.inf, np.nextafter(0.0, 1.0)]:
        with pytest.raises(HarnessError, match="status 1"):
            native.run(start=np.array(-1.0), limit=np.array(1.0), delta=np.array(delta))


def test_range_requires_static_contract_and_valid_stash(tmp_path: Path) -> None:
    with pytest.raises(CompileError, match="depends on input data"):
        compile_onnx(_model(T.FLOAT, None), tmp_path)
    with pytest.raises(CompileError, match="stash_type"):
        compile_onnx(_model(T.FLOAT16, 2, stash=T.INT32), tmp_path)


def test_range_avoids_quotient_underflow(tmp_path: Path) -> None:
    native = compile_onnx(_model(T.DOUBLE, 1), tmp_path).load()
    result = native.run(
        start=np.array(0.0), limit=np.array(np.nextafter(0.0, 1.0)), delta=np.array(2.0)
    )
    np.testing.assert_array_equal(result["y"], [0.0])


@pytest.mark.parametrize("elem_type", [T.INT16, T.INT32, T.INT64, T.FLOAT, T.DOUBLE])
def test_range_11_static_integer_progressions(elem_type: int, tmp_path: Path) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    native = compile_onnx(_model(elem_type, 5, version=11), tmp_path).load()
    result = native.run(
        start=np.array(6, dtype), limit=np.array(-4, dtype), delta=np.array(-2, dtype)
    )
    np.testing.assert_array_equal(result["y"], [6, 4, 2, 0, -2])


@pytest.mark.parametrize("elem_type", [T.INT32, T.INT64, T.DOUBLE])
def test_range_11_rejects_lossy_count(elem_type: int, tmp_path: Path) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    native = compile_onnx(_model(elem_type, 2, version=11), tmp_path).load()
    with pytest.raises(HarnessError, match="status 1"):
        native.run(
            start=np.array(0, dtype),
            limit=np.array(2**24 + 1, dtype),
            delta=np.array(2**24, dtype),
        )


def test_range_11_rejects_floating_recurrence(tmp_path: Path) -> None:
    native = compile_onnx(_model(T.FLOAT, 4, version=11), tmp_path).load()
    with pytest.raises(HarnessError, match="status 1"):
        native.run(
            start=np.array(0, np.float32),
            limit=np.array(1, np.float32),
            delta=np.array(0.25, np.float32),
        )


def test_legacy_range_rejects_known_fractional_bounds_before_emission(
    tmp_path: Path,
) -> None:
    model = _model(T.DOUBLE, 4, version=11)
    model.graph.initializer.append(helper.make_tensor("start", T.DOUBLE, [], [1.5]))
    with pytest.raises(CompileError, match="exact integer"):
        compile_onnx(model, tmp_path)
