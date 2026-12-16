from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import TensorProto as T, defs, helper, numpy_helper

from fnnx.extras.compilers.c import CompiledModel, HarnessError, compile_onnx


def _constant(
    tmp_path: Path,
    op: str,
    inputs: list[np.ndarray],
    dtype: int,
    **attributes: int | float,
) -> CompiledModel:
    constants = [numpy_helper.from_array(x, f"k{i}") for i, x in enumerate(inputs)]
    node = helper.make_node(op, [c.name for c in constants], ["out"])
    node.attribute.extend(helper.make_attribute(k, v) for k, v in attributes.items())
    graph = helper.make_graph(
        [node],
        "constant",
        [],
        [helper.make_tensor_value_info("out", dtype, None)],
        initializer=constants,
    )
    # Exercise the version-faithful Cast path, and older integer Div evaluators.
    opset = min(25, defs.onnx_opset_version()) if op in {"Cast", "ReduceMean"} else 17
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    return compile_onnx(model, tmp_path).load()


@pytest.mark.parametrize("name", ["int8", "int16", "int32", "int64", "uint64"])
def test_integer_division_uses_exact_truncating_broadcast(
    tmp_path: Path, name: str
) -> None:
    dtype = np.dtype(name)
    limits = np.iinfo(dtype)
    signed = dtype.kind == "i"
    numerators = np.array([[limits.max - 1], [limits.min], [17]], dtype)
    divisors = np.array([3, 7, -7, -2] if signed else [3, 7], dtype)
    model = _constant(
        tmp_path,
        "Div",
        [numerators, divisors],
        helper.np_dtype_to_tensor_dtype(dtype),
    )
    assert not model.report["kernels"]
    expected = [
        [
            (abs(x) // abs(y)) * (-1 if (x < 0) != (y < 0) else 1)
            for y in divisors.tolist()
        ]
        for x in numerators.ravel().tolist()
    ]
    np.testing.assert_array_equal(model.run()["out"], np.array(expected, dtype))


def test_integer_division_folds_valid_shapes_and_rejects_zero(tmp_path: Path) -> None:
    x = np.array([2**63 - 2, -17], np.int64)
    good = _constant(tmp_path, "Div", [x, np.array(7, np.int64)], T.INT64)
    assert not good.report["kernels"]
    np.testing.assert_array_equal(good.run()["out"], [(2**63 - 2) // 7, -2])
    bad = _constant(tmp_path, "Div", [x, np.array(0, np.int64)], T.INT64)
    with pytest.raises(HarnessError, match="status 1"):
        bad.run()


@pytest.mark.parametrize("value", [-1.0, 2.0**64, np.inf, np.nan])
def test_constant_unsigned_cast_checks_the_truncated_value(
    tmp_path: Path, value: float
) -> None:
    good = _constant(tmp_path, "Cast", [np.array([-0.5, 1.99])], T.UINT64, to=T.UINT64)
    np.testing.assert_array_equal(good.run()["out"], [0, 1])
    bad = _constant(tmp_path, "Cast", [np.array(value)], T.UINT64, to=T.UINT64)
    with pytest.raises(HarnessError, match="status 1"):
        bad.run()


def test_constant_power_preserves_invalid_cast_failure(tmp_path: Path) -> None:
    model = _constant(
        tmp_path, "Pow", [np.array(2, np.int32), np.array(31, np.float32)], T.INT32
    )
    with pytest.raises(HarnessError, match="status 1"):
        model.run()


def test_constant_gemm_preserves_low_bits_and_checks_scaled_values(
    tmp_path: Path,
) -> None:
    x = np.array([[2**60 + 15]], np.int64)
    exact = _constant(tmp_path, "Gemm", [x, np.ones_like(x)], T.INT64)
    np.testing.assert_array_equal(exact.run()["out"], x)
    u = np.array([[7]], np.uint32)
    negative = _constant(tmp_path, "Gemm", [u, np.ones_like(u)], T.UINT32, alpha=-0.5)
    with pytest.raises(HarnessError, match="status 1"):
        negative.run()


def test_constant_qlinearconv_preserves_wrapped_bias(tmp_path: Path) -> None:
    x = np.ones((1, 1, 1, 1), np.uint8)
    scale = np.array(1, np.float32)
    model = _constant(
        tmp_path,
        "QLinearConv",
        [
            x,
            scale,
            np.array(0, np.uint8),
            np.zeros_like(x),
            scale,
            np.array(1, np.uint8),
            np.array(2**25, np.float32),
            np.array(128, np.uint8),
            np.array([-(2**31)], np.int32),
        ],
        T.UINT8,
    )
    # -2**31 - 1 wraps to INT32_MAX before requantization.
    assert model.run()["out"].item() == 192


@pytest.mark.parametrize("name", ["int64", "uint64"])
def test_constant_singleton_mean_preserves_low_bits(tmp_path: Path, name: str) -> None:
    dtype = np.dtype(name)
    x = np.array([np.iinfo(dtype).max - 30], dtype)
    model = _constant(
        tmp_path, "ReduceMean", [x], helper.np_dtype_to_tensor_dtype(dtype)
    )
    np.testing.assert_array_equal(model.run()["out"], x)


@pytest.mark.parametrize(
    ("op", "values"),
    [
        ("ReduceL2", [50000, 0]),
        ("ReduceLogSum", [0, 0]),
        ("ReduceLogSumExp", [2**31 - 1] * 3),
    ],
)
def test_constant_integer_reductions_preserve_failure(
    tmp_path: Path, op: str, values: list[int]
) -> None:
    model = _constant(tmp_path, op, [np.array(values, np.int32)], T.INT32)
    with pytest.raises(HarnessError, match="status 1"):
        model.run()
