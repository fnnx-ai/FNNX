from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, NodeProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.onnx import kernels
from fnnx.extras.compilers.c.onnx.registry import KernelRegistry
from fnnx.extras.compilers.c.onnx.frontend import prepare_model
from fnnx.extras.compilers.c.onnx.loader import load_model


def _model(
    nodes: list[NodeProto],
    initializers: list[TensorProto],
    shape: list[int | str],
    *,
    dtype: int = TensorProto.FLOAT,
    opset: int = 18,
) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            nodes,
            "coefficients",
            [helper.make_tensor_value_info("x", dtype, shape)],
            [helper.make_tensor_value_info("y", dtype, None)],
            initializers,
        ),
        opset_imports=[helper.make_opsetid("", opset)],
    )


def _fill(dtype: int, value: float) -> NodeProto:
    return helper.make_node(
        "ConstantOfShape",
        ["dims"],
        ["w"],
        value=helper.make_tensor("", dtype, [1], [value]),
    )


@pytest.mark.parametrize("opset", [9, 20, 21, 23, 24, 25])
def test_repeated_gemm_coefficients_keep_their_shape_but_use_one_scalar(
    tmp_path: Path, opset: int
) -> None:
    bias = np.arange(18, dtype=np.float64)
    model = _model(
        [
            _fill(TensorProto.DOUBLE, -0.5),
            helper.make_node("Gemm", ["x", "w", "b"], ["y"], transB=1),
        ],
        [
            numpy_helper.from_array(np.array([18, 32], dtype=np.int64), "dims"),
            numpy_helper.from_array(bias, "b"),
        ],
        ["batch", 32],
        dtype=TensorProto.DOUBLE,
        opset=opset,
    )
    prepared = prepare_model(load_model(model))
    assert prepared.model.graph.node[0].op_type == "ConstantOfShape"
    assert list(prepared.scalar_weights["w"].dims) == [1]
    result = compile_onnx(model, tmp_path, runtime_dims={"batch": 5})
    assert result.report["memory"]["weights_bytes"] == 8 + bias.nbytes
    assert result.report["memory"]["arena_bytes"] == 0
    compiled = result.load()
    for batch in (1, 5, 2):
        x = np.arange(batch * 32, dtype=np.float64).reshape(batch, 32)
        expected = -0.5 * x.sum(axis=1, keepdims=True) + bias
        np.testing.assert_array_equal(compiled.run(x=x)["y"], expected)


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("uniform", [False, True])
def test_grouped_convolution_with_mixed_storage(
    tmp_path: Path, transpose: bool, uniform: bool
) -> None:
    rng = np.random.default_rng(864)
    op = "ConvTranspose" if transpose else "Conv"
    shape = (4, 128, 3) if transpose else (256, 2, 3)
    w = rng.integers(-2, 3, size=shape).astype(np.float32)
    if uniform:
        w.fill(0.25)
    bias = np.full(256, -2.0, dtype=np.float32)
    x = rng.integers(-3, 5, size=(1, 4, 6)).astype(np.float32)
    model = _model(
        [helper.make_node(op, ["x", "w", "b"], ["y"], group=2)],
        [numpy_helper.from_array(w, "w"), numpy_helper.from_array(bias, "b")],
        list(x.shape),
    )
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["weights_bytes"] == (4 if uniform else w.nbytes) + 4
    expected = np.tile(bias[None, :, None], (1, 1, 8 if transpose else 4))
    for group in range(2):
        inputs = slice(2 * group, 2 * group + 2)
        outputs = slice(128 * group, 128 * group + 128)
        for tap in range(3):
            if transpose:
                expected[0, outputs, tap : tap + 6] += (
                    w[inputs, :, tap].T @ x[0, inputs, :]
                )
            else:
                expected[0, outputs, :] += (
                    w[outputs, :, tap] @ x[0, inputs, tap : tap + 4]
                )
    np.testing.assert_array_equal(result.load().run(x=x)["y"], expected)


def test_uniform_left_operand_and_full_rank_bias(tmp_path: Path) -> None:
    model = _model(
        [helper.make_node("Gemm", ["w", "x", "b"], ["y"], transA=1, beta=2.0)],
        [
            numpy_helper.from_array(np.full((32, 16), -2.0, dtype=np.float32), "w"),
            numpy_helper.from_array(np.full((16, 16), 1.5, dtype=np.float32), "b"),
        ],
        [32, 16],
    )
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["weights_bytes"] == 8
    x = np.arange(512, dtype=np.float32).reshape(32, 16)
    expected = np.tile(-2 * x.sum(axis=0) + 3, (16, 1))
    np.testing.assert_array_equal(result.load().run(x=x)["y"], expected)


@pytest.mark.parametrize("extra", ["consumer", "output", "capture"])
def test_visible_or_shared_weight_keeps_dense_storage(
    tmp_path: Path, extra: str
) -> None:
    model = _model(
        [
            _fill(TensorProto.FLOAT, -1.0),
            helper.make_node("Gemm", ["x", "w"], ["y"]),
        ],
        [numpy_helper.from_array(np.array([32, 16], dtype=np.int64), "dims")],
        [2, 32],
    )
    other = "w" if extra == "output" else "z"
    model.graph.output.append(
        helper.make_tensor_value_info(
            other, TensorProto.FLOAT, [32 if extra == "output" else 2, 16]
        )
    )
    inputs = {"x": np.arange(64, dtype=np.float32).reshape(2, 32)}
    if extra != "output":
        model.graph.input.append(
            helper.make_tensor_value_info("index", TensorProto.INT64, [2])
        )
        inputs["index"] = np.asarray([30, 7], dtype=np.int64)
    if extra == "consumer":
        model.graph.node.append(helper.make_node("Gather", ["w", "index"], ["z"]))
    if extra == "capture":
        model.graph.input.append(
            helper.make_tensor_value_info("flag", TensorProto.BOOL, [])
        )
        inputs["flag"] = np.asarray(True)
        branch = helper.make_graph(
            [helper.make_node("Gather", ["w", "index"], ["selected"])],
            "body",
            [],
            [helper.make_tensor_value_info("selected", TensorProto.FLOAT, [2, 16])],
        )
        model.graph.node.append(
            helper.make_node(
                "If", ["flag"], ["z"], then_branch=branch, else_branch=branch
            )
        )
    result = compile_onnx(model, tmp_path)
    w = np.full((32, 16), -1.0, dtype=np.float32)
    assert result.report["memory"]["weights_bytes"] == w.nbytes
    outputs = result.load().run(inputs)
    np.testing.assert_array_equal(outputs["y"], inputs["x"] @ w)
    np.testing.assert_array_equal(
        outputs[other], w if extra == "output" else w[[30, 7]]
    )


def test_nearly_uniform_weights_and_signed_zeros_remain_dense(tmp_path: Path) -> None:
    w = np.zeros((32, 16), dtype=np.float32)
    w[8, 1] = -0.0
    b = np.full((16, 16), 0.25, dtype=np.float32)
    b[9, 12] += 0.01
    model = _model(
        [helper.make_node("Gemm", ["x", "w", "b"], ["y"])],
        [numpy_helper.from_array(w, "w"), numpy_helper.from_array(b, "b")],
        [16, 32],
    )
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["weights_bytes"] == w.nbytes + b.nbytes
    x = np.arange(512, dtype=np.float32).reshape(16, 32)
    np.testing.assert_array_equal(result.load().run(x=x)["y"], b)


def test_constant_expressions_still_fold() -> None:
    model = _model(
        [
            _fill(TensorProto.FLOAT, -1.0),
            helper.make_node("Gemm", ["x", "w"], ["y"]),
        ],
        [
            numpy_helper.from_array(np.array([32, 16], dtype=np.int64), "dims"),
            numpy_helper.from_array(np.ones((2, 32), dtype=np.float32), "x"),
        ],
        [2, 32],
    )
    prepared = prepare_model(load_model(model))
    assert not prepared.model.graph.node
    np.testing.assert_array_equal(
        numpy_helper.to_array(prepared.model.graph.initializer[0]),
        np.full((2, 16), -32),
    )


@pytest.mark.parametrize("op", ["Add", "Sub", "Mul", "Div"])
@pytest.mark.parametrize("equal_shape", [False, True])
def test_uniform_weights_on_both_sides_of_arithmetic(
    tmp_path: Path, op: str, equal_shape: bool
) -> None:
    shape = (3, 5, 4)
    coefficient = np.full(shape if equal_shape else (5, 1), 2.0, dtype=np.float32)
    dense = np.arange(60, dtype=np.float32).reshape(shape) + 1
    model = _model(
        [
            helper.make_node(op, ["w", "x"], ["a"]),
            helper.make_node(op, ["a", "w"], ["b"]),
            helper.make_node(op, ["b", "dense"], ["y"]),
        ],
        [
            numpy_helper.from_array(coefficient, "w"),
            numpy_helper.from_array(dense, "dense"),
        ],
        list(shape),
    )
    x = np.arange(60, dtype=np.float32).reshape(shape) + 2
    operation = {
        "Add": np.add,
        "Sub": np.subtract,
        "Mul": np.multiply,
        "Div": np.divide,
    }[op]
    expected = operation(operation(operation(coefficient, x), coefficient), dense)
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["weights_bytes"] == 4 + dense.nbytes
    np.testing.assert_array_equal(result.load().run(x=x)["y"], expected)


@pytest.mark.parametrize("opset", [9, 15])
@pytest.mark.parametrize("uniform", ["scale", "bias", "mean", "variance", "all"])
def test_normalization_accepts_independent_channel_strides(
    tmp_path: Path, opset: int, uniform: str
) -> None:
    names = ["scale", "bias", "mean", "variance"]
    coefficients = [
        np.full(7, i + 1, dtype=np.float32)
        if uniform in ("all", key)
        else np.arange(7, dtype=np.float32) + i + 1
        for i, key in enumerate(names)
    ]
    model = _model(
        [helper.make_node("BatchNormalization", ["x", *names], ["y"], epsilon=0.25)],
        [numpy_helper.from_array(a, name) for a, name in zip(coefficients, names)],
        [2, 7, 3],
        opset=opset,
    )
    x = np.arange(42, dtype=np.float32).reshape(2, 7, 3) - 5
    scale, bias, mean, variance = (v[:, None] for v in coefficients)
    expected = scale * (x - mean) / np.sqrt(variance + 0.25) + bias
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["weights_bytes"] == (
        16 if uniform == "all" else 4 + 3 * 28
    )
    np.testing.assert_allclose(result.load().run(x=x)["y"], expected, rtol=1e-6)


def test_training_normalization_uses_full_parameter_storage(tmp_path: Path) -> None:
    names = ["scale", "bias", "mean", "variance"]
    values = [np.full(5, i + 1, dtype=np.float32) for i in range(4)]
    model = _model(
        [
            helper.make_node(
                "BatchNormalization",
                ["x", *names],
                ["y", "mu", "var"],
                training_mode=1,
                epsilon=0.25,
            )
        ],
        [numpy_helper.from_array(a, name) for a, name in zip(values, names)],
        [2, 5, 3],
    )
    x = np.arange(30, dtype=np.float32).reshape(2, 5, 3)
    mean = x.mean(axis=(0, 2), keepdims=True)
    variance = x.var(axis=(0, 2), keepdims=True)
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["weights_bytes"] == sum(a.nbytes for a in values)
    np.testing.assert_allclose(
        result.load().run(x=x)["y"],
        (x - mean) / np.sqrt(variance + 0.25) + 2,
        rtol=1e-6,
    )


def test_unregistered_revisions_keep_full_operands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _model(
        [helper.make_node("Add", ["x", "w"], ["y"])],
        [numpy_helper.from_array(np.ones(4, dtype=np.float32), "w")],
        [4],
        opset=5,
    )
    model.graph.output[0].type.tensor_type.shape.dim.add(dim_value=4)
    assert "w" in prepare_model(load_model(model)).scalar_weights
    monkeypatch.setattr(kernels, "KERNELS", KernelRegistry())
    assert not prepare_model(load_model(model)).scalar_weights
