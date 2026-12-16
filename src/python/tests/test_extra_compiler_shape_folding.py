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
