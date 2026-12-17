from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper

from fnnx.extras.compilers.c import CompileError, compile_onnx


def _model(
    op: str,
    *shapes: tuple[int, ...],
    opset: int = 1,
    **attributes: int | float | list[int],
) -> ModelProto:
    inputs = [
        helper.make_tensor_value_info(f"x{i}", TensorProto.FLOAT, shape)
        for i, shape in enumerate(shapes)
    ]
    node = helper.make_node(op, [v.name for v in inputs], ["y"])
    node.attribute.extend(helper.make_attribute(k, v) for k, v in attributes.items())
    output = helper.make_tensor_value_info("y", TensorProto.FLOAT, shapes[0])
    return helper.make_model(
        helper.make_graph([node], "early", inputs, [output]),
        opset_imports=[helper.make_opsetid("", opset)],
    )


@pytest.mark.parametrize(
    "op", ["Relu", "LeakyRelu", "Sigmoid", "HardSigmoid", "Elu", "Selu"]
)
def test_first_activation_defaults(tmp_path: Path, op: str) -> None:
    x = np.array([[-5.0, -0.75, -0.01], [0.0, 0.5, 5.0]], np.float32)
    expected = {
        "Relu": np.maximum(x, 0),
        "LeakyRelu": np.where(x < 0, x * 0.01, x),
        "Sigmoid": 1 / (1 + np.exp(-x)),
        "HardSigmoid": np.clip(x * 0.2 + 0.5, 0, 1),
        "Elu": np.where(x < 0, np.expm1(x), x),
        "Selu": 1.0507 * np.where(x < 0, 1.6732 * np.expm1(x), x),
    }
    model = _model(op, x.shape, consumed_inputs=[1])
    actual = compile_onnx(model, tmp_path).load().run(x0=x)["y"]
    np.testing.assert_allclose(actual, expected[op], rtol=1e-6)


@pytest.mark.parametrize("opset", [1, 5])
def test_prelu_uses_channel_axis(tmp_path: Path, opset: int) -> None:
    x = np.arange(-12, 12, dtype=np.float32).reshape(2, 3, 4)
    slope = np.array([0.25, 0.5, -0.75], np.float32)
    model = _model("PRelu", x.shape, slope.shape, opset=opset)
    actual = compile_onnx(model, tmp_path).load().run(x0=x, x1=slope)["y"]
    np.testing.assert_array_equal(actual, np.where(x < 0, x * slope[None, :, None], x))
    with pytest.raises(CompileError, match="slope per channel"):
        compile_onnx(_model("PRelu", x.shape, (4,), opset=opset), tmp_path / "bad")


def test_first_batchnorm_uses_supplied_statistics(tmp_path: Path) -> None:
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2)
    scale = np.array([0.5, -1.0, 2.0], np.float32)
    bias = np.array([1.0, 3.0, -1.0], np.float32)
    mean = bias * 2
    variance = scale**2
    model = _model(
        "BatchNormalization",
        x.shape,
        *[(3,)] * 4,
        consumed_inputs=[0, 0, 0, 1, 1],
        is_test=1,
        epsilon=0.25,
    )
    actual = (
        compile_onnx(model, tmp_path)
        .load()
        .run(
            x0=x,
            x1=scale,
            x2=bias,
            x3=mean,
            x4=variance,
        )["y"]
    )
    expected = (x - mean[:, None, None]) * (scale / np.sqrt(variance + 0.25))[
        :, None, None
    ]
    np.testing.assert_allclose(
        actual, expected + bias[:, None, None], atol=1e-6, rtol=1e-6
    )


@pytest.mark.parametrize("attributes", [{}, {"is_test": 1, "spatial": 0}])
def test_first_batchnorm_requires_spatial_inference(
    tmp_path: Path,
    attributes: dict[str, int],
) -> None:
    model = _model(
        "BatchNormalization",
        (1, 3, 2, 2),
        *[(3,)] * 4,
        consumed_inputs=[0, 0, 0, 1, 1],
        **attributes,
    )
    with pytest.raises(CompileError, match="spatial inference"):
        compile_onnx(model, tmp_path)


def test_first_instance_norm_per_batch_and_channel(tmp_path: Path) -> None:
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2) ** 2
    scale = np.array([0.5, -1.0, 2.0], np.float32)
    bias = np.array([1.0, 3.0, -1.0], np.float32)
    model = _model("InstanceNormalization", x.shape, scale.shape, bias.shape)
    actual = compile_onnx(model, tmp_path).load().run(x0=x, x1=scale, x2=bias)["y"]
    normalized = (x - x.mean(axis=(2, 3), keepdims=True)) / np.sqrt(
        x.var(axis=(2, 3), keepdims=True) + 1e-5
    )
    np.testing.assert_allclose(
        actual,
        normalized * scale[:, None, None] + bias[:, None, None],
        rtol=1e-6,
        atol=1e-6,
    )
