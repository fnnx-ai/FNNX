from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto as T, checker, helper, numpy_helper

from fnnx.extras.compilers.c import CompileError, compile_onnx

_BINARY = {
    "Add": np.add,
    "Sub": np.subtract,
    "Mul": np.multiply,
    "Div": np.divide,
    "Pow": np.power,
    "Equal": np.equal,
    "Greater": np.greater,
    "Less": np.less,
    "And": np.logical_and,
    "Or": np.logical_or,
    "Xor": np.logical_xor,
}
_UNARY = {
    "Abs": np.abs,
    "Neg": np.negative,
    "Ceil": np.ceil,
    "Floor": np.floor,
    "Tanh": np.tanh,
    "Exp": np.exp,
    "Reciprocal": np.reciprocal,
    "Sqrt": np.sqrt,
    "Log": np.log,
}


def _model(
    op: str,
    version: int,
    *inputs: np.ndarray,
    **attrs: int | float,
) -> ModelProto:
    tensors = [
        helper.make_tensor_value_info(
            f"x{i}", helper.np_dtype_to_tensor_dtype(value.dtype), value.shape
        )
        for i, value in enumerate(inputs)
    ]
    node = helper.make_node(op, [v.name for v in tensors], ["out"])
    node.attribute.extend(helper.make_attribute(k, v) for k, v in attrs.items())
    return helper.make_model(
        helper.make_graph(
            [node], "early", tensors, [helper.make_empty_tensor_value_info("out")]
        ),
        opset_imports=[helper.make_opsetid("", version)],
    )


@pytest.mark.parametrize("op", _BINARY)
@pytest.mark.parametrize("axis", [None, 0, 1, 2])
def test_one_way_broadcast_in_early_schemas(
    tmp_path: Path, op: str, axis: int | None
) -> None:
    shape = (2, 3, 4)
    selected = 2 if axis is None else axis
    x = np.arange(24).reshape(shape) % 4 + 1
    y = np.arange(shape[selected]) + 1
    if op in {"And", "Or", "Xor"}:
        x, y = x % 2 == 0, y % 2 == 0
    elif op != "Equal":
        x, y = x.astype(np.float32), y.astype(np.float32)
    attrs = {"broadcast": 1}
    if axis is not None:
        attrs["axis"] = axis
    version = 1 if axis in (None, 1) else 5
    native = compile_onnx(_model(op, version, x, y, **attrs), tmp_path).load()
    reference_shape = tuple(
        size if i == selected else 1 for i, size in enumerate(shape)
    )
    expected = _BINARY[op](x, y.reshape(reference_shape))
    actual = native.run(x0=x, x1=y)["out"]
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("op", ["Add", "Mul", "Pow", "Equal", "Less", "Xor"])
@pytest.mark.parametrize("version", [1, 6])
def test_singleton_rhs_and_incompatible_broadcasts(
    tmp_path: Path, op: str, version: int
) -> None:
    dtype = {"Equal": np.int32, "Xor": np.bool_}.get(op, np.float64)
    x: np.ndarray = np.array([[1, 0, 1], [0, 2, 3]], dtype=dtype)
    for i, shape in enumerate([(), (1, 1), (1, 3), (2, 1)]):
        y: np.ndarray = np.full(shape, 1, dtype=dtype)
        model = _model(op, version, x, y, broadcast=1)
        actual = compile_onnx(model, tmp_path / str(i)).load().run(x0=x, x1=y)["out"]
        np.testing.assert_array_equal(actual, _BINARY[op](x, y))
    for bad in [
        _model(op, version, x, np.ones((1, 2), dtype=dtype), broadcast=1),
        _model(op, version, x[:1], x, broadcast=1),
        _model(op, version, x, x[:1]),
        _model(op, version, x, x[0]),
        _model(op, version, x, x[0], broadcast=1, axis=2),
        _model(op, version, x, x, broadcast=2),
    ]:
        with pytest.raises(CompileError):
            compile_onnx(bad, tmp_path / "bad")


@pytest.mark.parametrize("op", ["Add", "Sub", "Mul", "Div"])
@pytest.mark.parametrize("rhs", [(1, 4, 2), (3, 1, 2), (3, 4, 1)])
def test_legacy_axis_aligns_singleton_dimensions(
    tmp_path: Path, op: str, rhs: tuple[int, ...]
) -> None:
    x = np.arange(96, dtype=np.float64).reshape(2, 3, 4, 2, 2)
    y = np.arange(1, np.prod(rhs) + 1, dtype=np.float64).reshape(rhs)
    model = _model(op, 6, x, y, broadcast=1, axis=1)
    model.graph.output[0].CopyFrom(
        helper.make_tensor_value_info("out", T.DOUBLE, x.shape)
    )
    checker.check_model(model, full_check=True)
    actual = compile_onnx(model, tmp_path).load().run(x0=x, x1=y)["out"]
    np.testing.assert_array_equal(actual, _BINARY[op](x, y[None, ..., None]))


@pytest.mark.parametrize("op", _UNARY)
def test_old_unary_with_missing_result_type(tmp_path: Path, op: str) -> None:
    x = np.array([0.75, 1.25, 2.0])
    model = _model(op, 1, x)
    actual = compile_onnx(model, tmp_path).load().run(x0=x)["out"]
    np.testing.assert_allclose(actual, _UNARY[op](x), rtol=1e-14)
    with pytest.raises(CompileError):
        compile_onnx(_model(op, 5, x.astype(np.int32)), tmp_path / "wrong_dtype")


@pytest.mark.parametrize("op", ["Sum", "Mean", "Min", "Max"])
def test_old_variadics_require_matching_inputs(tmp_path: Path, op: str) -> None:
    x = np.arange(12, dtype=np.float32).reshape(3, 2, 2)
    model = _model(op, 1, *x)
    actual = compile_onnx(model, tmp_path).load().run(x0=x[0], x1=x[1], x2=x[2])["out"]
    np.testing.assert_array_equal(actual, getattr(np, op.lower())(x, axis=0))
    with pytest.raises(CompileError):
        compile_onnx(_model(op, 1, x[0], x[0, 0]), tmp_path / "wrong_shape")


@pytest.mark.parametrize("version", [1, 5, 6])
@pytest.mark.parametrize("transpose_a,transpose_b", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_gemm_infers_transposed_shape_and_broadcasts(
    tmp_path: Path, version: int, transpose_a: int, transpose_b: int
) -> None:
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.arange(12, dtype=np.float32).reshape(3, 4)
    c = np.array([[2], [4]], dtype=np.float32)
    left, right = (a.T.copy() if transpose_a else a), (b.T.copy() if transpose_b else b)
    model = _model(
        "Gemm",
        version,
        left,
        right,
        c,
        transA=transpose_a,
        transB=transpose_b,
        alpha=1.5,
        beta=-0.25,
        broadcast=1,
    )
    actual = compile_onnx(model, tmp_path).load().run(x0=left, x1=right, x2=c)["out"]
    np.testing.assert_array_equal(actual, 1.5 * (a @ b) - 0.25 * c)


@pytest.mark.parametrize("version", [1, 6])
def test_old_gemm_requires_compatible_c_even_with_zero_beta(
    tmp_path: Path, version: int
) -> None:
    x = np.ones((2, 3), np.float32)
    for bad in [
        _model("Gemm", version, x, x.T),
        _model("Gemm", version, x, x.T, np.ones((2,), np.float32)),
        _model("Gemm", version, x, x.T, x, broadcast=1, beta=0.0),
    ]:
        with pytest.raises(CompileError):
            compile_onnx(bad, tmp_path)


def test_matrix_products_chain_through_untyped_intermediates(tmp_path: Path) -> None:
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    y = x.T.copy()
    b = np.array([1.5, 2], dtype=np.float32)
    model = _model("Gemm", 1, x, y, b, broadcast=1)
    graph = model.graph
    graph.node[0].output[0] = "matrix"
    graph.node.extend(
        [
            helper.make_node("Sub", ["matrix", "x2"], ["centered"], broadcast=1),
            helper.make_node("Clip", ["centered"], ["limited"], max=26.0),
            helper.make_node("MatMul", ["limited", "x0"], ["out"]),
        ]
    )
    actual = compile_onnx(model, tmp_path).load().run(x0=x, x1=y, x2=b)["out"]
    np.testing.assert_array_equal(actual, np.minimum(x @ y, 26) @ x)


def test_legacy_math_rejects_malformed_declarations(tmp_path: Path) -> None:
    x = np.ones((2, 2), np.float32)
    wrong_output = _model("Add", 1, x, x)
    wrong_output.graph.output[0].CopyFrom(
        helper.make_tensor_value_info("out", T.FLOAT, [2, 3])
    )
    for bad in [
        wrong_output,
        _model("Add", 1, x),
        _model("Sub", 1, x, x, x),
        _model("Mul", 1, x, x.astype(np.float64)),
        _model("Abs", 1, x, axis=1),
        _model("Clip", 1, x, min=2),
        _model("Equal", 1, x, x),
        _model("MatMul", 1, x, x, transB=1),
        _model("Gemm", 1, x, x, x, axis=1),
    ]:
        with pytest.raises(CompileError):
            compile_onnx(bad, tmp_path)


def test_ir3_weights_and_symbolic_batch(tmp_path: Path) -> None:
    x = np.arange(12, dtype=np.float32).reshape(4, 3)
    w = np.arange(6, dtype=np.float32).reshape(3, 2)
    b = np.array([3, -1], dtype=np.float32)
    model = _model("Gemm", 1, x, w, b, broadcast=1)
    model.ir_version = 3
    graph = model.graph
    graph.input[0].type.tensor_type.shape.dim[0].dim_param = "batch"
    graph.initializer.extend(
        [numpy_helper.from_array(w, "x1"), numpy_helper.from_array(b, "x2")]
    )
    graph.output[0].CopyFrom(
        helper.make_tensor_value_info("out", T.FLOAT, ["batch", 2])
    )
    checker.check_model(model)
    compiled = compile_onnx(model, tmp_path, runtime_dims={"batch": 4}).load()
    for rows in (4, 1, 2):
        result = compiled.run(x0=x[:rows])["out"]
        np.testing.assert_array_equal(result, x[:rows] @ w + b)


def test_constant_rhs_uses_legacy_axis_not_numpy_suffix(tmp_path: Path) -> None:
    x = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    y = np.array([1.5, 3], dtype=np.float32)
    model = _model("Sub", 1, x, y, broadcast=1, axis=0)
    model.graph.initializer.extend(
        [numpy_helper.from_array(x, "x0"), numpy_helper.from_array(y, "x1")]
    )
    del model.graph.input[:]
    result = compile_onnx(model, tmp_path).load().run()["out"]
    np.testing.assert_array_equal(result, x - y[:, None, None])
    model.graph.node[0].attribute.extend([helper.make_attribute("axis", 2)])
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path / "duplicate")
