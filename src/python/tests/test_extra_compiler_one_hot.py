from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import TensorProto as T, defs, helper

from fnnx.extras.compilers.c import HarnessError, compile_onnx

needs_28 = pytest.mark.skipif(
    defs.onnx_opset_version() < 28, reason="ONNX opset 28 required"
)


def _run(
    path: Path,
    version: int,
    indices: np.ndarray,
    values: np.ndarray,
    depth: int,
    width: int | None = None,
) -> np.ndarray:
    tensor = helper.make_tensor_value_info
    dtype = helper.np_dtype_to_tensor_dtype
    graph = helper.make_graph(
        [helper.make_node("OneHot", ["indices", "depth", "values"], ["y"], axis=0)],
        "classes",
        [
            tensor("indices", dtype(indices.dtype), indices.shape),
            tensor("depth", T.FLOAT16, []),
            tensor("values", dtype(values.dtype), [2]),
        ],
        [
            tensor(
                "y",
                dtype(values.dtype),
                [width if width is not None else depth, len(indices)],
            )
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", version)])
    compiled = compile_onnx(model, path).load()
    return compiled.run(
        indices=indices, values=values, depth=np.array(depth, np.float16)
    )["y"]


@pytest.mark.parametrize("version", [9, 11])
def test_one_hot_bounds_depend_on_revision(tmp_path: Path, version: int) -> None:
    indices = np.array([-(2**63), -4, -3, -1, 0, 2, 3, 7, 2**63 - 1], np.int64)
    values = np.array([1.25, -3.5], np.float16)
    out = _run(tmp_path, version, indices, values, 3)
    expected = np.full((3, len(indices)), values[0], np.float16)
    expected[0, 4] = expected[2, 5] = values[1]
    if version >= 11:
        expected[0, 2] = expected[2, 3] = values[1]
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.float16])
def test_narrow_indices_cannot_wrap_the_depth(tmp_path: Path, dtype: type) -> None:
    indices: np.ndarray = np.array([0, 31, 127], dtype)
    out = _run(tmp_path, 18, indices, np.array([0, 1], np.int32), 256)
    np.testing.assert_array_equal(out, np.eye(256, dtype=np.int32)[:, [0, 31, 127]])
    with pytest.raises(HarnessError, match="status 1"):
        _run(tmp_path, 18, indices, np.array([0, 1], np.int32), 255, 256)


@needs_28
def test_one_hot_bfloat_values_are_not_integer_codes(tmp_path: Path) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(T.BFLOAT16)
    indices = np.array([0, -3, 1, -1, 3], np.int32)
    values = np.array([-0.0, np.inf], dtype)
    out = _run(tmp_path, 28, indices, values, 2)
    expected = np.array(
        [[np.inf, -0.0, -0.0, -0.0, -0.0], [-0.0, -0.0, np.inf, np.inf, -0.0]], dtype
    )
    np.testing.assert_array_equal(out.view(np.uint16), expected.view(np.uint16))


@pytest.mark.parametrize("version", [9, 11, 28])
def test_one_hot_converts_float_indices_before_wrapping(
    tmp_path: Path, version: int
) -> None:
    if defs.onnx_opset_version() < version:
        pytest.skip(f"ONNX opset {version} required")
    indices = np.array(
        [
            -3.95,
            -1.2,
            -0.6,
            0.3,
            1.99,
            2.1,
            3.8,
            -4.01,
            -np.inf,
            np.nan,
            np.inf,
            np.finfo(np.float64).max,
            -(2.0**63),
            2.0**63,
        ]
    )
    values = np.array([-0.0, np.inf], np.float32)
    result = _run(tmp_path, version, indices, values, 3)
    expected = np.full((3, len(indices)), -0.0, dtype=np.float32)
    expected[0, [2, 3]] = expected[1, 4] = expected[2, 5] = np.inf
    if version >= 11:
        expected[0, 0] = expected[2, 1] = np.inf
    np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))
    assert _run(tmp_path, version, indices, values, 0).shape == (0, len(indices))


def test_one_hot_preserves_fractional_index_rules_for_constant_operands(
    tmp_path: Path,
) -> None:
    from onnx import numpy_helper

    indices = np.array([1.5, -1.5, -4, 4], np.float32)
    values = np.array([-0.0, np.inf], np.float32)
    graph = helper.make_graph(
        [helper.make_node("OneHot", ["indices", "depth", "values"], ["y"])],
        "fixed",
        [],
        [helper.make_tensor_value_info("y", T.FLOAT, [4, 3])],
        initializer=[
            numpy_helper.from_array(indices, "indices"),
            numpy_helper.from_array(np.array(3, np.int64), "depth"),
            numpy_helper.from_array(values, "values"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    result = compile_onnx(model, tmp_path).load().run()["y"]
    expected = np.full((4, 3), -0.0, dtype=np.float32)
    expected[0, 1] = expected[1, 2] = np.inf
    np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))
