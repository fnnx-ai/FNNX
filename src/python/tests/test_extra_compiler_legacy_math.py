from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper

from fnnx.extras.compilers.c import CompileError, compile_onnx
from fnnx.extras.compilers.c.onnx.folding import evaluator_is_version_faithful


def _model(
    op: str,
    *shapes: tuple[int, ...],
    opset: int = 6,
    **attributes: int,
) -> ModelProto:
    inputs = [
        helper.make_tensor_value_info(f"x{i}", TensorProto.FLOAT, shape)
        for i, shape in enumerate(shapes)
    ]
    node = helper.make_node(op, [v.name for v in inputs], ["y"])
    node.attribute.extend(helper.make_attribute(k, v) for k, v in attributes.items())
    return helper.make_model(
        helper.make_graph(
            [node], "legacy", inputs, [helper.make_empty_tensor_value_info("y")]
        ),
        opset_imports=[helper.make_opsetid("", opset)],
    )


@pytest.mark.parametrize("op", ["Add", "Sub", "Mul", "Div", "Pow"])
def test_explicit_legacy_broadcast_axis(tmp_path: Path, op: str) -> None:
    model = _model(op, (2, 3, 4), (3,), broadcast=1, axis=1)
    x = np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4)
    rhs = np.array([3, 1, 2], np.float32)
    operation = {
        "Add": np.add,
        "Sub": np.subtract,
        "Mul": np.multiply,
        "Div": np.divide,
        "Pow": np.power,
    }[op]
    actual = compile_onnx(model, tmp_path).load().run(x0=x, x1=rhs)["y"]
    np.testing.assert_allclose(actual, operation(x, rhs[None, :, None]), rtol=1e-6)


@pytest.mark.parametrize("op", ["Sum", "Mean", "Min", "Max"])
def test_legacy_variadic_ops_do_not_broadcast(tmp_path: Path, op: str) -> None:
    with pytest.raises(CompileError):
        compile_onnx(_model(op, (3, 4), (4,)), tmp_path)
    model = _model(op, (2,), (2,), (2,))
    x = np.array([[-3, 1], [2, 4], [1, 1]], np.float32)
    actual = compile_onnx(model, tmp_path).load().run(x0=x[0], x1=x[1], x2=x[2])["y"]
    np.testing.assert_allclose(actual, getattr(np, op.lower())(x, axis=0))


@pytest.mark.parametrize("op", ["Softmax", "LogSoftmax", "Hardmax"])
@pytest.mark.parametrize("opset", [6, 12])
def test_legacy_softmax_flattens_trailing_axes(
    tmp_path: Path, op: str, opset: int
) -> None:
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    x[0, 0, 0] = -1000
    model = _model(op, (2, 3, 4), opset=opset)
    actual = compile_onnx(model, tmp_path).load().run(x0=x)["y"]
    centered = x - x.max(axis=(1, 2), keepdims=True)
    total = np.exp(centered).sum(axis=(1, 2), keepdims=True)
    expected = {
        "Softmax": np.exp(centered) / total,
        "LogSoftmax": centered - np.log(total),
        "Hardmax": centered == 0,
    }
    np.testing.assert_allclose(actual, expected[op], rtol=1e-6)


def test_legacy_prelu_applies_slope_to_channels(tmp_path: Path) -> None:
    x = -np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    slopes = np.array([1.0, 0.25, 0.5], np.float32)
    model = _model("PRelu", (2, 3, 4), (3,))
    actual = compile_onnx(model, tmp_path).load().run(x0=x, x1=slopes)["y"]
    np.testing.assert_array_equal(actual, x * slopes[None, :, None])


@pytest.mark.parametrize("opset", [6, 9, 12])
def test_legacy_matrix_products(tmp_path: Path, opset: int) -> None:
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    y = np.arange(12, dtype=np.float32).reshape(3, 4)
    bias = np.arange(4, dtype=np.float32)
    for op in ["Gemm", "MatMul"]:
        if op == "Gemm":
            attrs = {"broadcast": 1} if opset == 6 else {}
            model = _model(op, (2, 3), (3, 4), (4,), opset=opset, **attrs)
            actual = (
                compile_onnx(model, tmp_path / op).load().run(x0=x, x1=y, x2=bias)["y"]
            )
            np.testing.assert_allclose(actual, x @ y + bias)
        else:
            model = _model(op, (2, 3), (3, 4), opset=opset)
            actual = compile_onnx(model, tmp_path / op).load().run(x0=x, x1=y)["y"]
            np.testing.assert_allclose(actual, x @ y)


@pytest.mark.parametrize("opset", [6, 7, 9])
def test_legacy_batch_normalization_inference(tmp_path: Path, opset: int) -> None:
    shape = (2, 3, 2)
    x = np.arange(12, dtype=np.float32).reshape(shape)
    attrs = {"is_test": 1} if opset == 6 else {}
    model = _model("BatchNormalization", shape, *[(3,)] * 4, opset=opset, **attrs)
    scale = np.array([1, 0.5, 2], np.float32)
    bias = np.arange(3, dtype=np.float32)
    mean = scale * 2
    variance = scale + 1
    actual = (
        compile_onnx(model, tmp_path)
        .load()
        .run(x0=x, x1=scale, x2=bias, x3=mean, x4=variance)["y"]
    )
    expected = (x - mean[:, None]) * scale[:, None] / np.sqrt(
        variance[:, None] + 1e-5
    ) + bias[:, None]
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_legacy_modes_require_explicit_support(tmp_path: Path) -> None:
    for model in [
        _model("Add", (2, 3), (3,)),
        _model("Mul", (2, 3), (3,), axis=2, broadcast=1),
        _model("Gemm", (2, 3), (3, 4), (4,)),
        _model("BatchNormalization", (2, 3, 4), *[(3,)] * 4, is_test=0),
        _model("BatchNormalization", (2, 3, 4), *[(3,)] * 4, is_test=1, spatial=0),
    ]:
        with pytest.raises(CompileError):
            compile_onnx(model, tmp_path)


@pytest.mark.parametrize("transpose_a", [0, 1])
@pytest.mark.parametrize("transpose_b", [0, 1])
@pytest.mark.parametrize("broadcast", [0, 1])
@pytest.mark.parametrize("beta", [0.0, 1.0, 2.0])
def test_legacy_gemm_bias_scaling(
    tmp_path: Path, transpose_a: int, transpose_b: int, broadcast: int, beta: float
) -> None:
    assert not evaluator_is_version_faithful("", "Gemm", 6)
    rng = np.random.default_rng(814)
    a = rng.normal(size=(3, 5)).astype(np.float32)
    b = rng.normal(size=(5, 2)).astype(np.float32)
    bias = rng.normal(size=(2,) if broadcast else (3, 2)).astype(np.float32)
    left = a.T if transpose_a else a
    right = b.T if transpose_b else b
    model = _model(
        "Gemm",
        left.shape,
        right.shape,
        bias.shape,
        transA=transpose_a,
        transB=transpose_b,
        broadcast=broadcast,
    )
    model.graph.node[0].attribute.extend(
        [helper.make_attribute("alpha", 0.5), helper.make_attribute("beta", beta)]
    )
    native = compile_onnx(model, tmp_path).load()
    result = native.run(
        x0=np.ascontiguousarray(left), x1=np.ascontiguousarray(right), x2=bias
    )
    np.testing.assert_allclose(
        result["y"], 0.5 * (a @ b) + beta * bias, rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("opset", [6, 9])
def test_legacy_batchnorm_constants_use_inference_statistics(
    tmp_path: Path, opset: int
) -> None:
    assert not evaluator_is_version_faithful("", "BatchNormalization", opset)
    attrs = {"is_test": 1} if opset == 6 else {}
    model = _model("BatchNormalization", (2, 1, 2), *[(1,)] * 4, opset=opset, **attrs)
    values = [
        np.arange(4, dtype=np.float32).reshape(2, 1, 2),
        np.array([3], np.float32),
        np.array([2], np.float32),
        np.array([7], np.float32),
        np.array([4], np.float32),
    ]
    for entry, value in zip(model.graph.input, values, strict=True):
        model.graph.initializer.append(
            helper.make_tensor(
                entry.name, TensorProto.FLOAT, value.shape, value.flatten().tolist()
            )
        )
    del model.graph.input[:]
    outputs = compile_onnx(model, tmp_path).load().run({})
    np.testing.assert_allclose(
        outputs["y"], (values[0] - 7) * 3 / np.sqrt(4.00001) + 2, rtol=1e-6
    )
