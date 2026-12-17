import shutil
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto as T, defs, helper, numpy_helper

from fnnx.extras.compilers.c import CompileError, compile_onnx, harness

pytestmark = pytest.mark.skipif(
    not any(shutil.which(name) for name in harness.COMPILER_CANDIDATES),
    reason="no system C compiler available",
)


def _model(op: str, elem_type: int, count: int, **attributes: float) -> ModelProto:
    names = ["x", "gate"] if op == "SwiGLU" else ["x"]
    node = helper.make_node(op, names, ["y"])
    node.attribute.extend(helper.make_attribute(k, v) for k, v in attributes.items())
    return helper.make_model(
        helper.make_graph(
            [node],
            "activation",
            [helper.make_tensor_value_info(name, elem_type, [count]) for name in names],
            [helper.make_tensor_value_info("y", elem_type, [count])],
        ),
        opset_imports=[helper.make_opsetid("", defs.onnx_opset_version())],
    )


def _decimal_activation(op: str, value: float) -> float:
    if np.isnan(value):
        return value
    with localcontext() as context:
        context.prec = 360
        x = Decimal.from_float(value)
        if op == "Softplus":
            if abs(x) > 1000:
                return max(0.0, value)
            return float((1 + x.exp()).ln())
        if value >= 0:
            return value * (2 if op == "Selu" else 1)
        alpha = Decimal("0.5")
        scaled = x / alpha if op == "Celu" else x
        exponential = Decimal(0) if scaled < -1000 else scaled.exp()
        return float(alpha * (exponential - 1) * (2 if op == "Selu" else 1))


@pytest.mark.parametrize("op", ["Celu", "Elu", "Selu", "Softplus"])
@pytest.mark.parametrize("elem_type", [T.FLOAT, T.DOUBLE])
def test_extreme_activations_match_high_precision(
    op: str, elem_type: int, tmp_path: Path
) -> None:
    if op == "Celu" and elem_type == T.DOUBLE and defs.onnx_opset_version() < 28:
        pytest.skip("Celu supports double from revision 28")
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    limits = np.finfo(dtype)
    positive = [
        0,
        limits.smallest_subnormal,
        limits.tiny,
        1e-14,
        1,
        90,
        720,
        limits.max,
        np.inf,
    ]
    x = np.array([*positive, *(-v for v in positive), np.nan], dtype=dtype)
    x[len(positive)] = -0.0
    attrs = {} if op == "Softplus" else {"alpha": 0.5}
    if op == "Selu":
        attrs["gamma"] = 2.0
    model = _model(op, elem_type, len(x), **attrs)
    with np.errstate(over="ignore"):
        expected = np.array([_decimal_activation(op, float(v)) for v in x], dtype=dtype)
    runtime = compile_onnx(model, tmp_path / "runtime").load().run(x=x)["y"]
    del model.graph.input[:]
    model.graph.initializer.append(numpy_helper.from_array(x, "x"))
    fixed = compile_onnx(model, tmp_path / "constant").load().run({})["y"]
    for result in (runtime, fixed):
        np.testing.assert_array_equal(np.isfinite(result), np.isfinite(expected))
        np.testing.assert_array_max_ulp(result, expected, maxulp=2)
        zeros = expected == 0
        np.testing.assert_array_equal(
            np.signbit(result[zeros]), np.signbit(expected[zeros])
        )


@pytest.mark.parametrize("elem_type", [T.FLOAT16, T.BFLOAT16])
@pytest.mark.parametrize("op", ["Celu", "Elu", "Sigmoid", "Swish", "SwiGLU"])
def test_half_activations_preserve_typed_intermediates(
    op: str, elem_type: int, tmp_path: Path
) -> None:
    if op in ("Celu", "SwiGLU") and defs.onnx_opset_version() < 28:
        pytest.skip("Operation requires revision 28 for half precision")
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    x = np.array(
        [-np.inf, -40, -3.3, -1.2, -0.00005, -0.0, 0.0, 1.3, 12, np.inf, np.nan],
        dtype=dtype,
    )
    gate = np.linspace(-1, 1, x.size).astype(dtype)
    alpha = np.asarray(1.33, dtype=dtype)
    attrs = {} if op == "Sigmoid" else {"alpha": 1.33}
    model = _model(op, elem_type, len(x), **attrs)
    feeds = {"x": x}
    with np.errstate(all="ignore"):
        if op in ("Elu", "Celu"):
            scaled = x / alpha if op == "Celu" else x
            negative = alpha * np.expm1(scaled.astype(np.float32)).astype(dtype)
            expected = np.where(x >= 0, x, negative)
        else:
            scaled = x if op == "Sigmoid" else x * alpha
            expected = (1 / (1 + np.exp(-scaled.astype(np.float64)))).astype(dtype)
            if op != "Sigmoid":
                expected *= x
            if op == "SwiGLU":
                feeds["gate"] = gate
                expected *= gate
    result = compile_onnx(model, tmp_path).load().run(feeds)["y"]
    assert result.dtype == dtype
    np.testing.assert_array_equal(np.isnan(result), np.isnan(expected))
    valid = ~np.isnan(expected)
    np.testing.assert_array_equal(
        result.view(np.uint16)[valid], expected.view(np.uint16)[valid]
    )


@pytest.mark.parametrize("alpha", [0.0, -0.0, np.inf, np.nan])
def test_celu_invalid_divisor_is_rejected(tmp_path: Path, alpha: float) -> None:
    model = _model("Celu", T.FLOAT, 1, alpha=alpha)
    with pytest.raises(CompileError, match="nonzero alpha"):
        compile_onnx(model, tmp_path)


@pytest.mark.skipif(
    defs.onnx_opset_version() < 28, reason="SwiGLU requires revision 28"
)
def test_swiglu_rejects_broadcasting(tmp_path: Path) -> None:
    model = _model("SwiGLU", T.FLOAT16, 5)
    model.graph.input[1].type.tensor_type.shape.dim[0].dim_value = 1
    with pytest.raises(CompileError, match="SwiGLU"):
        compile_onnx(model, tmp_path)
