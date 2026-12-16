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
