from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError


def _slice_model(
    shape: tuple[int, ...],
    output: tuple[int, ...],
    count: int,
    *,
    indices: int = TensorProto.INT64,
    axes: bool = True,
    steps: bool = True,
) -> ModelProto:
    operands = ["starts", "ends", "axes" if axes else "", "steps" if steps else ""]
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("Slice", ["x", *operands], ["y"])],
            "cut",
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, shape),
                *(
                    helper.make_tensor_value_info(name, indices, [count])
                    for name in operands
                    if name
                ),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, output)],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
    )


@pytest.mark.parametrize("indices", [TensorProto.INT32, TensorProto.INT64])
def test_slice_clamps_and_walks_different_axes(tmp_path: Path, indices: int) -> None:
    model = _slice_model((5, 6), (3, 3), 2, indices=indices)
    native = compile_onnx(model, tmp_path).load()
    dtype = np.int32 if indices == TensorProto.INT32 else np.int64
    low, high = np.iinfo(dtype).min, np.iinfo(dtype).max
    x = np.arange(30, dtype=np.float32).reshape(5, 6)
    for starts, ends, axes, steps, expected in (
        ([low, 0], [5, high], [0, 1], [2, 2], x[::2, ::2]),
        ([high, 4], [-7, low], [-1, -2], [-2, -2], x[::-2, ::-2]),
        ([1, 2], [4, 5], [0, 1], [1, 1], x[1:4, 2:5]),
    ):
        result = native.run(
            {
                "x": x,
                "starts": np.array(starts, dtype=dtype),
                "ends": np.array(ends, dtype=dtype),
                "axes": np.array(axes, dtype=dtype),
                "steps": np.array(steps, dtype=dtype),
            }
        )
        np.testing.assert_array_equal(result["y"], expected)


def test_slice_rejects_bad_operands_before_copying(tmp_path: Path) -> None:
    model = _slice_model((4, 6), (2, 3), 2)
    native = compile_onnx(model, tmp_path).load()
    x = np.arange(24, dtype=np.float32).reshape(4, 6)
    valid = {
        "x": x,
        "starts": np.array([0, 0], dtype=np.int64),
        "ends": np.array([2, 3], dtype=np.int64),
        "axes": np.array([0, 1], dtype=np.int64),
        "steps": np.array([1, 1], dtype=np.int64),
    }
    for key, invalid in (
        ("axes", [0, -2]),
        ("axes", [2, 1]),
        ("axes", [-3, 1]),
        ("steps", [1, 0]),
        ("ends", [3, 2]),
        ("ends", [4, 6]),
    ):
        with pytest.raises(HarnessError, match="status 1"):
            native.run({**valid, key: np.array(invalid, dtype=np.int64)})
    np.testing.assert_array_equal(native.run(valid)["y"], x[:2, :3])


def test_slice_accepts_mixed_constant_and_runtime_operands(tmp_path: Path) -> None:
    model = _slice_model((3, 6), (3, 2), 1, steps=False)
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([-1], dtype=np.int64), "axes")
    )
    native = compile_onnx(model, tmp_path).load()
    x = np.arange(18, dtype=np.float32).reshape(3, 6)
    for start in range(5):
        result = native.run(
            {
                "x": x,
                "starts": np.array([start], dtype=np.int64),
                "ends": np.array([start + 2], dtype=np.int64),
            }
        )
        np.testing.assert_array_equal(result["y"], x[:, start : start + 2])


def test_reverse_slice_bounds_and_extreme_steps(tmp_path: Path) -> None:
    model = _slice_model((5,), (1,), 1, axes=False)
    native = compile_onnx(model, tmp_path).load()
    x = np.arange(5, dtype=np.float32)
    low, high = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    # ONNX clamps even very negative starts to zero for a reverse slice.
    for start, end, step, expected in (
        (-9, -12, -1, 0),
        (4, low, low, 4),
        (1, high, high, 1),
    ):
        result = native.run(
            {
                "x": x,
                "starts": np.array([start], dtype=np.int64),
                "ends": np.array([end], dtype=np.int64),
                "steps": np.array([step], dtype=np.int64),
            }
        )
        np.testing.assert_array_equal(result["y"], [expected])


def test_empty_slice_validates_shape_without_accessing_data(tmp_path: Path) -> None:
    model = _slice_model((2, 0), (2, 0), 2, axes=False, steps=False)
    native = compile_onnx(model, tmp_path).load()
    feeds = {
        "x": np.empty((2, 0), dtype=np.float32),
        "starts": np.array([0, 0], dtype=np.int64),
        "ends": np.array([2, 1], dtype=np.int64),
    }
    assert native.run(feeds)["y"].shape == (2, 0)
    with pytest.raises(HarnessError, match="status 1"):
        native.run({**feeds, "ends": np.array([1, 0], dtype=np.int64)})


def test_slice_rejects_incompatible_vector_lengths(tmp_path: Path) -> None:
    model = _slice_model((3, 4), (1, 2), 2)
    model.graph.input[-1].type.tensor_type.shape.dim[0].dim_value = 1
    with pytest.raises(CompileError, match="length"):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("start", [-9, 2])
def test_constant_slice_clamps_before_multiplying_strides(
    tmp_path: Path, start: int
) -> None:
    model = _slice_model((3, 4), (1, 2), 2, axes=False)
    low = np.iinfo(np.int64).min
    for name, vector in (
        ("starts", [start, 0]),
        ("ends", [low, 4]),
        ("steps", [low, 2]),
    ):
        model.graph.initializer.append(
            numpy_helper.from_array(np.array(vector, dtype=np.int64), name)
        )
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    native = compile_onnx(model, tmp_path).load()
    np.testing.assert_array_equal(native.run({"x": x})["y"], x[[max(0, start)], ::2])
