from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from fnnx.extras.compilers.c import CompileError, compile_onnx
from fnnx.extras.compilers.c.onnx.frontend import prepare_model
from fnnx.extras.compilers.c.onnx.loader import load_model


@pytest.mark.parametrize("opset", [13, 17, 21, 23, 24])
def test_shape_pipeline_from_a_runtime_tensor(tmp_path: Path, opset: int) -> None:
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Shape", ["x"], ["shape"]),
                helper.make_node("Identity", ["shape"], ["copied"]),
                helper.make_node("Cast", ["copied"], ["as_int"], to=TensorProto.INT64),
                helper.make_node("Size", ["as_int"], ["rank"]),
                helper.make_node("Unsqueeze", ["rank", "axis"], ["length"]),
                helper.make_node(
                    "ConstantOfShape",
                    ["length"],
                    ["ones"],
                    value=numpy_helper.from_array(np.ones(1, dtype=np.int64)),
                ),
                helper.make_node("Concat", ["ones", "as_int"], ["target"], axis=0),
                helper.make_node("Expand", ["scalar", "target"], ["y"]),
            ],
            "expanded",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 3]),
                helper.make_tensor_value_info("scalar", TensorProto.FLOAT, []),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
            initializer=[
                numpy_helper.from_array(np.array([0], dtype=np.int64), "axis")
            ],
        ),
        opset_imports=[helper.make_opsetid("", opset)],
    )
    native = compile_onnx(model, tmp_path).load()
    for value in (0.25, -73.0):
        feeds = {
            "x": np.zeros((1, 2, 3), dtype=np.float32),
            "scalar": np.array(value, dtype=np.float32),
        }
        (expected,) = ReferenceEvaluator(model).run(None, feeds)
        np.testing.assert_array_equal(native.run(feeds)["y"], expected)


def test_shape_slice_and_size_use_only_metadata() -> None:
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Shape", ["x"], ["s"], start=-8, end=-1),
                helper.make_node("Size", ["x"], ["count"]),
            ],
            "metadata",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [128, 5, 3])],
            [
                helper.make_tensor_value_info("s", TensorProto.INT64, [2]),
                helper.make_tensor_value_info("count", TensorProto.INT64, []),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )
    prepared = prepare_model(load_model(model))
    values = {
        t.name: numpy_helper.to_array(t) for t in prepared.model.graph.initializer
    }
    np.testing.assert_array_equal(values["s"], [128, 5])
    np.testing.assert_array_equal(values["count"], 128 * 15)


def _range_model(start: int, limit: int, delta: int) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("Range", ["start", "limit", "delta"], ["y"])],
            "range",
            [],
            [helper.make_tensor_value_info("y", TensorProto.INT64, None)],
            initializer=[
                numpy_helper.from_array(np.array(value, dtype=np.int64), name)
                for name, value in (
                    ("start", start),
                    ("limit", limit),
                    ("delta", delta),
                )
            ],
        ),
        opset_imports=[helper.make_opsetid("", 11)],
    )


@pytest.mark.parametrize("bounds", [(-5, 11, 3), (9, -8, -4), (6, 6, 1)])
def test_integer_range_before_opset_27(
    tmp_path: Path, bounds: tuple[int, int, int]
) -> None:
    model = _range_model(*bounds)
    (expected,) = ReferenceEvaluator(model).run(None, {})
    native = compile_onnx(model, tmp_path).load()
    np.testing.assert_array_equal(native.run({})["y"], expected)


def test_integer_range_requires_static_inputs(tmp_path: Path) -> None:
    model = _range_model(5, 1, -2)
    del model.graph.initializer[1]
    model.graph.input.append(
        helper.make_tensor_value_info("limit", TensorProto.INT64, [])
    )
    with pytest.raises(CompileError, match="limit"):
        compile_onnx(model, tmp_path)


def test_integer_range_declines_inexact_float_trip_count() -> None:
    model = _range_model(0, 2**24 + 1, 2**24)
    prepared = prepare_model(load_model(model))
    assert [node.op_type for node in prepared.model.graph.node] == ["Range"]


def test_integer_range_preserves_endpoints_outside_exact_float_precision(
    tmp_path: Path,
) -> None:
    start = 2**62
    native = compile_onnx(_range_model(start, start + 7, 2), tmp_path).load()
    np.testing.assert_array_equal(
        native.run({})["y"], [start, start + 2, start + 4, start + 6]
    )


def _modulus(version: int, fmod: int, rhs: list[int]) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("Mod", ["x", "y"], ["remainder"], fmod=fmod)],
            "remainder",
            [],
            [
                helper.make_tensor_value_info(
                    "remainder", TensorProto.INT64, [5, len(rhs)]
                )
            ],
            initializer=[
                helper.make_tensor(
                    "x", TensorProto.INT64, [5, 1], [-(2**63), -7, 0, 7, 2**63 - 1]
                ),
                helper.make_tensor("y", TensorProto.INT64, [len(rhs)], rhs),
            ],
        ),
        opset_imports=[helper.make_opsetid("", version)],
    )


@pytest.mark.parametrize("version,truncate", [(10, 0), (10, 1), (13, 0), (23, 0)])
def test_exact_constant_mod_sign_and_extremes(version: int, truncate: int) -> None:
    rhs = [-(2**63), -3, -1, 1, 3, 2**63 - 1]
    prepared = prepare_model(load_model(_modulus(version, truncate, rhs)))
    assert not prepared.model.graph.node
    actual = numpy_helper.to_array(prepared.model.graph.initializer[0])
    expected = [
        [(abs(x) % abs(y)) * (-1 if x < 0 else 1) if truncate else x % y for y in rhs]
        for x in [-(2**63), -7, 0, 7, 2**63 - 1]
    ]
    assert actual.dtype == np.int64
    np.testing.assert_array_equal(actual, expected)


def test_constant_integer_mod_zero_and_bad_attribute() -> None:
    for mode, divisors in [(0, [1, 0]), (1, [0]), (2, [1])]:
        with pytest.raises(CompileError):
            prepare_model(load_model(_modulus(10, mode, divisors)))


def test_runtime_shape_modulus_binds_each_specialization(tmp_path: Path) -> None:
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Shape", ["x"], ["extent"]),
                helper.make_node("Mod", ["extent", "period"], ["width"]),
                helper.make_node("Expand", ["value", "width"], ["y"]),
            ],
            "cyclic_shape",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n"]),
                helper.make_tensor_value_info("value", TensorProto.FLOAT, []),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None])],
            initializer=[helper.make_tensor("period", TensorProto.INT64, [], [5])],
        ),
        opset_imports=[helper.make_opsetid("", 23)],
    )
    for n in (1, 5, 7, 14):
        result = compile_onnx(model, tmp_path / str(n), dim_bindings={"n": n})
        output = result.load().run(x=np.ones(n, dtype=np.float32), value=np.float32(-7))
        np.testing.assert_array_equal(output["y"], np.full(n % 5, -7, dtype=np.float32))
    del model.graph.initializer[:]
    model.graph.input.append(
        helper.make_tensor_value_info("period", TensorProto.INT64, [])
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
