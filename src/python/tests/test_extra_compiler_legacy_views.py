from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, NodeProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import CompileError, compile_onnx
from fnnx.extras.compilers.c.errors import HarnessError


def _model(
    *nodes: NodeProto,
    shape: tuple[int, ...] = (2, 3),
    output: tuple[int, ...] | None = None,
    constants: tuple[TensorProto, ...] = (),
    opset: int = 1,
    dtype: int = TensorProto.FLOAT,
) -> ModelProto:
    x = helper.make_tensor_value_info("x", dtype, shape)
    y = helper.make_tensor_value_info("y", dtype, output)
    return helper.make_model(
        helper.make_graph(nodes, "legacy", [x], [y], constants),
        opset_imports=[helper.make_opsetid("", opset)],
    )


@pytest.mark.parametrize("opset", [1, 3])
def test_first_concat_default_and_reshape_attribute(tmp_path: Path, opset: int) -> None:
    model = _model(
        helper.make_node("Concat", ["x", "x"], ["joined"]),
        helper.make_node("Transpose", ["joined"], ["t"], perm=[1, 0]),
        helper.make_node("Reshape", ["t"], ["y"], shape=[0, 1, -1]),
        opset=opset,
    )
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    actual = compile_onnx(model, tmp_path).load().run(x=x)["y"]
    np.testing.assert_array_equal(actual, np.concatenate([x, x], axis=1).T[:, None, :])


@pytest.mark.parametrize("lengths", ["attribute", "input", "equal"])
def test_split_and_concat_infer_unequal_bands(tmp_path: Path, lengths: str) -> None:
    split = helper.make_node("Split", ["x"], ["left", "right"], axis=1)
    constants: tuple[TensorProto, ...] = ()
    if lengths == "attribute":
        split.attribute.append(helper.make_attribute("split", [1, 3]))
    elif lengths == "input":
        split.input.append("widths")
        constants = (numpy_helper.from_array(np.array([1, 3], np.float32), "widths"),)
    model = _model(
        split,
        helper.make_node("Concat", ["right", "left"], ["y"], axis=1),
        shape=(2, 4),
        constants=constants,
    )
    x = np.arange(8, dtype=np.float32).reshape(2, 4)
    actual = compile_onnx(model, tmp_path).load().run(x=x)["y"]
    np.testing.assert_array_equal(
        actual, np.roll(x, -2 if lengths == "equal" else -1, 1)
    )


def _tile(tiles: float, axis: float, opset: int = 1) -> ModelProto:
    return _model(
        helper.make_node("Tile", ["x", "tiles", "axis"], ["y"]),
        constants=(
            numpy_helper.from_array(np.array(tiles, np.float32), "tiles"),
            numpy_helper.from_array(np.array([axis], np.float32), "axis"),
        ),
        opset=opset,
    )


@pytest.mark.parametrize("axis,count", [(0, 2), (1, 3), (-1, 0)])
@pytest.mark.parametrize("opset", [1, 5])
def test_first_tile_repeats_a_single_axis(
    tmp_path: Path,
    opset: int,
    axis: int,
    count: int,
) -> None:
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    model = _tile(count, axis, opset)
    actual = compile_onnx(model, tmp_path).load().run(x=x)["y"]
    np.testing.assert_array_equal(
        actual, np.tile(x, (count, 1) if axis == 0 else (1, count))
    )


@pytest.mark.parametrize(
    "count,axis",
    [(-1, 1), (0.25, 0), (1, 0.5), (1, 2), (2, -3), (np.inf, 1), (1, np.nan)],
)
def test_tile_rejects_invalid_scalars(
    tmp_path: Path, count: float, axis: float
) -> None:
    with pytest.raises(CompileError):
        compile_onnx(_tile(count, axis), tmp_path)


@pytest.mark.parametrize(
    "shape", [[-1, -1], [3, 0], [1, -2], [1, 1, 0], [4, -1], [3, 2]]
)
def test_first_reshape_rejects_impossible_or_conflicting_layouts(
    tmp_path: Path,
    shape: list[int],
) -> None:
    model = _model(
        helper.make_node("Reshape", ["x"], ["y"], shape=shape),
        output=(2, 3),
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("lengths", [[1, 2, 0], [-1, 4], [2, 2], [2, 1]])
def test_split_rejects_conflicting_bands(tmp_path: Path, lengths: list[int]) -> None:
    model = _model(
        helper.make_node("Split", ["x"], ["y", "rhs"], axis=1, split=lengths),
        output=(2, 1),
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize(
    "elem_type", [TensorProto.FLOAT16, TensorProto.FLOAT, TensorProto.DOUBLE]
)
def test_first_tile_guards_runtime_scalars(tmp_path: Path, elem_type: int) -> None:
    model = _model(
        helper.make_node("Tile", ["x", "tiles", "axis"], ["y"]),
        output=(2, 6),
        dtype=elem_type,
    )
    for name in ("tiles", "axis"):
        model.graph.input.append(helper.make_tensor_value_info(name, elem_type, []))
    compiled = compile_onnx(model, tmp_path).load()
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    x = np.arange(6, dtype=dtype).reshape(2, 3)
    for axis in (1, -1):
        actual = compiled.run(
            x=x, tiles=np.array(2, dtype), axis=np.array(axis, dtype)
        )["y"]
        np.testing.assert_array_equal(actual, np.tile(x, (1, 2)))
    for count, bad_axis in [
        (2, 0),
        (2, 1.5),
        (1.5, 1),
        (np.nan, 1),
        (3, 1),
        (-2, 1),
        (0.001, 1),
        (2, np.inf),
    ]:
        with pytest.raises(HarnessError, match="status 1"):
            compiled.run(
                x=x, tiles=np.array(count, dtype), axis=np.array(bad_axis, dtype)
            )


def test_split_checks_runtime_half_lengths(tmp_path: Path) -> None:
    model = _model(
        helper.make_node("Split", ["x", "sizes"], ["y", "rhs"], axis=1),
        output=(2, 1),
        dtype=TensorProto.FLOAT16,
    )
    model.graph.input.append(
        helper.make_tensor_value_info("sizes", TensorProto.FLOAT16, [2])
    )
    model.graph.output.append(
        helper.make_tensor_value_info("rhs", TensorProto.FLOAT16, [2, 2])
    )
    compiled = compile_onnx(model, tmp_path).load()
    x = np.arange(6, dtype=np.float16).reshape(2, 3)
    result = compiled.run(x=x, sizes=np.array([1, 2], np.float16))
    np.testing.assert_array_equal(result["y"], x[:, :1])
    np.testing.assert_array_equal(result["rhs"], x[:, 1:])
    for sizes in ([2, 1], [1.5, 1.5], [1, np.nan], [0.001, 2], [-1, 2]):
        with pytest.raises(HarnessError, match="status 1"):
            compiled.run(x=x, sizes=np.array(sizes, np.float16))


def test_tile_empty_extent_still_checks_floating_controls(tmp_path: Path) -> None:
    model = _model(
        helper.make_node("Tile", ["x", "tiles", "axis"], ["y"]),
        shape=(0, 3),
        output=(0, 3),
        dtype=TensorProto.DOUBLE,
    )
    for name in ("tiles", "axis"):
        model.graph.input.append(
            helper.make_tensor_value_info(name, TensorProto.DOUBLE, [])
        )
    compiled = compile_onnx(model, tmp_path).load()
    x = np.empty((0, 3))
    for count, axis in [(7.0, 0.0), (0.0, 0.0), (1.0, 1.0)]:
        actual = compiled.run(x=x, tiles=np.array(count), axis=np.array(axis))["y"]
        np.testing.assert_array_equal(actual, x)
    for count in (1e-12, -1.0, float(2**63), np.nan, np.inf):
        with pytest.raises(HarnessError, match="status 1"):
            compiled.run(x=x, tiles=np.array(count), axis=np.array(0.0))


@pytest.mark.parametrize("opset", [1, 4, 9])
@pytest.mark.parametrize(("start", "end"), [(100, 103), (2, 1), (-10, -5), (-2, 4)])
def test_attribute_slice_clips_to_empty(
    tmp_path: Path, opset: int, start: int, end: int
) -> None:
    node = helper.make_node("Slice", ["x"], ["s"], starts=[start], ends=[end], axes=[1])
    model = _model(node, helper.make_node("Transpose", ["s"], ["y"]), opset=opset)
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    y = compile_onnx(model, tmp_path).load().run(x=x)["y"]
    np.testing.assert_array_equal(y, x[:, start:end].T, strict=True)
