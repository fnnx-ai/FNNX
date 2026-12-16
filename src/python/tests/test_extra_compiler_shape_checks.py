from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import TensorProto, ValueInfoProto, helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import HarnessError


def _tensor(
    name: str, dims: tuple[int, ...], dtype: int = TensorProto.FLOAT
) -> ValueInfoProto:
    return helper.make_tensor_value_info(name, dtype, dims)


@pytest.mark.parametrize(
    ("op", "source", "target", "valid", "other", "invalid"),
    [
        ("Reshape", (2, 3, 5), (2, 15), [2, -1], [0, 15], [5, 6]),
        ("Reshape", (6, 2), (3, 4), [-1, 4], [3, 4], [-1, -1]),
        ("Squeeze", (1, 3, 1, 1), (3, 1), [0, -2], [3, 0], [1, 0]),
        ("Unsqueeze", (7, 1), (1, 7, 1, 1), [0, 2], [-1, -4], [0, -4]),
        ("Expand", (3, 1), (3, 4), [1, 4], [3, 4], [2, 4]),
        ("Expand", (3, 2), (3, 2), [2], [1], [-1]),
        ("Tile", (3, 2), (6, 6), [2, 3], [2, 3], [3, 2]),
    ],
)
def test_checked_view_operands(
    tmp_path: Path,
    op: str,
    source: tuple[int, ...],
    target: tuple[int, ...],
    valid: list[int],
    other: list[int],
    invalid: list[int],
) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node(op, ["x", "layout"], ["y"])],
            "views",
            [_tensor("x", source), _tensor("layout", (len(valid),), TensorProto.INT64)],
            [_tensor("y", target)],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    native = compile_onnx(model, tmp_path).load()
    x = np.arange(np.prod(source), dtype=np.float32).reshape(source)
    if op == "Expand":
        expected = np.broadcast_to(x, target)
    elif op == "Tile":
        expected = np.tile(x, valid)
    else:
        expected = x.reshape(target)
    for shape in [valid, other]:
        actual = native.run(x=x, layout=np.array(shape, np.int64))
        np.testing.assert_array_equal(actual["y"], expected)
    with pytest.raises(HarnessError, match="status 1"):
        native.run(x=x, layout=np.array(invalid, np.int64))


def test_split_checks_each_band_before_copy(tmp_path: Path) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Split", ["x", "sizes"], ["a", "b"], axis=-1)],
            "bands",
            [_tensor("x", (3, 5)), _tensor("sizes", (2,), TensorProto.INT64)],
            [_tensor("a", (3, 1)), _tensor("b", (3, 4))],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    native = compile_onnx(model, tmp_path).load()
    x = np.arange(15, dtype=np.float32).reshape(3, 5)
    result = native.run(x=x, sizes=np.array([1, 4], np.int64))
    np.testing.assert_array_equal(result["a"], x[:, :1])
    np.testing.assert_array_equal(result["b"], x[:, 1:])
    with pytest.raises(HarnessError, match="status 1"):
        native.run(x=x, sizes=np.array([4, 1], np.int64))


def test_topk_checks_the_fixed_axis_extent(tmp_path: Path) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("TopK", ["x", "k"], ["values", "indices"], axis=0)],
            "ranked",
            [_tensor("x", (5, 2)), _tensor("k", (1,), TensorProto.INT64)],
            [_tensor("values", (2, 2)), _tensor("indices", (2, 2), TensorProto.INT64)],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    native = compile_onnx(model, tmp_path).load()
    x = np.arange(10, dtype=np.float32).reshape(5, 2)
    result = native.run(x=x, k=np.array([2], np.int64))
    np.testing.assert_array_equal(result["indices"], [[4, 4], [3, 3]])
    np.testing.assert_array_equal(result["values"], x[::-1][:2])
    for k in (-1, 0, 3, 2**62):
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=x, k=np.array([k], np.int64))


def test_onehot_truncates_runtime_depth_before_comparison(tmp_path: Path) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("OneHot", ["x", "depth", "values"], ["y"])],
            "hot",
            [
                _tensor("x", (2,), TensorProto.INT64),
                _tensor("depth", ()),
                _tensor("values", (2,)),
            ],
            [_tensor("y", (2, 3))],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    native = compile_onnx(model, tmp_path).load()
    x = np.array([1, 0], np.int64)
    values = np.array([0, 1], np.float32)
    result = native.run(x=x, depth=np.array(3.75, np.float32), values=values)
    np.testing.assert_array_equal(result["y"], [[0, 1, 0], [1, 0, 0]])
    for depth in (2, np.inf, np.nan):
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=x, depth=np.array(depth, np.float32), values=values)


@pytest.mark.parametrize("op", ["HannWindow", "HammingWindow", "BlackmanWindow"])
def test_window_folding_checks_length_and_preserves_input(
    tmp_path: Path, op: str
) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node(op, ["length"], ["y"], periodic=0)],
            "window",
            [_tensor("length", (), TensorProto.INT32)],
            [_tensor("y", (7,)), _tensor("length", (), TensorProto.INT32)],
        ),
        opset_imports=[helper.make_opsetid("", 20)],
    )
    native = compile_onnx(model, tmp_path).load()
    result = native.run(length=np.array(7, np.int32))
    # ONNX uses the exact Hamming coefficients, NumPy rounds them to 0.54 and 0.46.
    expected = {
        "HannWindow": np.hanning(7),
        "HammingWindow": (25 - 21 * np.cos(np.arange(7) * np.pi / 3)) / 46,
        "BlackmanWindow": np.blackman(7),
    }[op]
    np.testing.assert_allclose(result["y"], expected, atol=1e-6)
    assert result["length"].item() == 7
    with pytest.raises(HarnessError, match="status 1"):
        native.run(length=np.array(6, np.int32))


def test_crop_constraints_follow_unsorted_axes(tmp_path: Path) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("CenterCropPad", ["x", "dims"], ["y"], axes=[-1, 0])],
            "crop",
            [_tensor("x", (6, 8)), _tensor("dims", (2,), TensorProto.INT64)],
            [_tensor("y", (4, 2))],
        ),
        opset_imports=[helper.make_opsetid("", 20)],
    )
    native = compile_onnx(model, tmp_path).load()
    x = np.arange(48, dtype=np.float32).reshape(6, 8)
    result = native.run({"x": x, "dims": np.array([2, 4], np.int64)})
    np.testing.assert_array_equal(result["y"], x[1:5, 3:5])
    with pytest.raises(HarnessError, match="status 1"):
        native.run({"x": x, "dims": np.array([4, 2], np.int64)})


def test_constant_of_shape_stores_one_element(tmp_path: Path) -> None:
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "ConstantOfShape",
                    ["fill"],
                    ["y"],
                    value=helper.make_tensor("c", TensorProto.INT32, [1], [-7]),
                )
            ],
            "filled",
            [_tensor("fill", (2,), TensorProto.INT64)],
            [_tensor("y", (12, 16), TensorProto.INT32)],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    artifact = compile_onnx(model, tmp_path)
    assert artifact.report["memory"]["weights_bytes"] == 4
    native = artifact.load()
    result = native.run(fill=np.array([12, 16], np.int64))
    np.testing.assert_array_equal(result["y"], np.full((12, 16), -7))
    with pytest.raises(HarnessError, match="status 1"):
        native.run(fill=np.array([16, 12], np.int64))


def test_grid_checks_spatial_extents_and_allows_any_channels(tmp_path: Path) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("AffineGrid", ["theta", "size"], ["y"], align_corners=1)],
            "grid",
            [_tensor("theta", (1, 2, 3)), _tensor("size", (4,), TensorProto.INT64)],
            [_tensor("y", (1, 3, 5, 2))],
        ),
        opset_imports=[helper.make_opsetid("", 20)],
    )
    native = compile_onnx(model, tmp_path).load()
    theta = np.eye(2, 3, dtype=np.float32)[None, ...]
    for channels in [1, 7]:
        result = native.run(theta=theta, size=np.array([1, channels, 3, 5], np.int64))
        np.testing.assert_allclose(result["y"][0, 0, :, 0], np.linspace(-1, 1, 5))
    with pytest.raises(HarnessError, match="status 1"):
        native.run(theta=theta, size=np.array([1, 1, 5, 3], np.int64))


def test_col2im_runtime_block_geometry(tmp_path: Path) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Col2Im", ["x", "image", "block"], ["y"])],
            "images",
            [
                _tensor("x", (1, 4, 20)),
                _tensor("image", (2,), TensorProto.INT64),
                _tensor("block", (2,), TensorProto.INT64),
            ],
            [_tensor("y", (1, 2, 5, 5))],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    native = compile_onnx(model, tmp_path).load()
    x = np.arange(80, dtype=np.float32).reshape(1, 4, 20)
    image = np.array([5, 5], np.int64)
    for height, width in [(1, 2), (2, 1)]:
        expected = np.zeros((1, 2, 5, 5), np.float32)
        columns = x.reshape(1, 2, height, width, 6 - height, 6 - width)
        for i in range(height):
            for j in range(width):
                expected[:, :, i : i + 6 - height, j : j + 6 - width] += columns[
                    :, :, i, j
                ]
        got = native.run(x=x, image=image, block=np.array([height, width], np.int64))
        np.testing.assert_array_equal(got["y"], expected)
    for invalid in [(0, 2), (-1, 2), (2, 2), (2**62, 1)]:
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=x, image=image, block=np.array(invalid, np.int64))
    with pytest.raises(HarnessError, match="status 1"):
        native.run(x=x, image=image + 1, block=np.array([1, 2], np.int64))
