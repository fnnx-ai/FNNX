from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import TensorProto as T, helper, numpy_helper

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
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 25)])
    return compile_onnx(model, tmp_path).load()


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
