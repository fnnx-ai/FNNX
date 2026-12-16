from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError


def _pool_model(
    op: str,
    version: int,
    *,
    shape: tuple[int, ...] = (1, 1, 4),
    indices: bool = False,
    **attrs: int | str | list[int],
) -> ModelProto:
    outputs = [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)]
    if indices:
        outputs.append(helper.make_tensor_value_info("index", TensorProto.INT64, None))
    node = helper.make_node(op, ["x"], [out.name for out in outputs])
    node.attribute.extend(
        helper.make_attribute(name, value) for name, value in attrs.items()
    )
    return helper.make_model(
        helper.make_graph(
            [node],
            "legacy_pool",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
            outputs,
        ),
        opset_imports=[helper.make_opsetid("", version)],
    )


@pytest.mark.parametrize("version", [1, 6, 7, 9, 22])
def test_average_pool_excludes_padding_by_default(tmp_path: Path, version: int) -> None:
    model = _pool_model("AveragePool", version, kernel_shape=[3], pads=[1, 1])
    values = np.array([[[1, 2, 3, 4]]], dtype=np.float32)
    result = compile_onnx(model, tmp_path).load().run({"x": values})
    np.testing.assert_array_equal(result["y"], [[[1.5, 2.0, 3.0, 3.5]]])


def test_legacy_constant_pool_keeps_the_same_padding_divisor(tmp_path: Path) -> None:
    model = _pool_model("AveragePool", 6, kernel_shape=[2], pads=[1, 0])
    x = np.array([[[2, 4, 8, 16]]], dtype=np.float32)
    model.graph.initializer.append(numpy_helper.from_array(x, "x"))
    result = compile_onnx(model, tmp_path).load().run({})
    np.testing.assert_array_equal(result["y"], [[[2, 3, 6, 12]]])


@pytest.mark.parametrize("version", [1, 6, 8, 10, 11, 12])
def test_max_pool_ignores_outside_positions_even_for_negative_data(
    tmp_path: Path, version: int
) -> None:
    model = _pool_model("MaxPool", version, kernel_shape=[2], pads=[1, 1], strides=[2])
    x = np.array([[[-4, -3, -5, -6]]], dtype=np.float32)
    result = compile_onnx(model, tmp_path).load().run({"x": x})
    np.testing.assert_array_equal(result["y"], [[[-4, -3, -6]]])


@pytest.mark.parametrize("version", [8, 10, 11, 12])
def test_max_pool_indices_and_storage_order(tmp_path: Path, version: int) -> None:
    model = _pool_model(
        "MaxPool",
        version,
        shape=(1, 1, 2, 3),
        indices=True,
        kernel_shape=[2, 2],
        storage_order=1,
    )
    x = np.array([[[[4, 6, 1], [9, 0, 8]]]], dtype=np.float32)
    result = compile_onnx(model, tmp_path).load().run({"x": x})
    np.testing.assert_array_equal(result["y"], [[[[9, 8]]]])
    np.testing.assert_array_equal(result["index"], [[[[1, 5]]]])


@pytest.mark.parametrize("version", [10, 11, 12])
def test_legacy_max_pool_respects_dilation_and_ceil_mode(
    tmp_path: Path, version: int
) -> None:
    model = _pool_model(
        "MaxPool",
        version,
        shape=(1, 1, 6),
        kernel_shape=[2],
        dilations=[2],
        strides=[2],
        ceil_mode=1,
    )
    x = np.array([[[1, 9, 2, 7, 3, 8]]], dtype=np.float32)
    result = compile_onnx(model, tmp_path).load().run({"x": x})
    np.testing.assert_array_equal(result["y"], [[[2, 3, 3]]])


@pytest.mark.parametrize("version", [10, 11, 19])
def test_average_pool_does_not_inherit_v1_across_schema_changes(
    tmp_path: Path, version: int
) -> None:
    model = _pool_model(
        "AveragePool", version, kernel_shape=[2], pads=[1, 0], count_include_pad=1
    )
    with pytest.raises(CompileError, match="not supported at opset version"):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("version", [7, 9, 22])
def test_average_pool_honors_the_include_pad_flag(tmp_path: Path, version: int) -> None:
    model = _pool_model(
        "AveragePool", version, kernel_shape=[2], pads=[1, 0], count_include_pad=1
    )
    x = np.array([[[2, 4, 8, 16]]], dtype=np.float32)
    result = compile_onnx(model, tmp_path).load().run({"x": x})
    np.testing.assert_array_equal(result["y"], [[[1, 3, 6, 12]]])


@pytest.mark.parametrize(
    ("op", "version", "attribute", "value"),
    [
        ("AveragePool", 6, "count_include_pad", 1),
        ("AveragePool", 6, "ceil_mode", 1),
        ("AveragePool", 6, "dilations", [2]),
        ("AveragePool", 7, "ceil_mode", 1),
        ("AveragePool", 9, "dilations", [2]),
        ("MaxPool", 6, "storage_order", 0),
        ("MaxPool", 8, "dilations", [2]),
    ],
)
def test_later_attributes_are_not_valid_in_older_schemas(
    tmp_path: Path, op: str, version: int, attribute: str, value: int | list[int]
) -> None:
    model = _pool_model(op, version, kernel_shape=[2])
    model.graph.node[0].attribute.append(helper.make_attribute(attribute, value))
    with pytest.raises(CompileError, match=attribute):
        compile_onnx(model, tmp_path)


def test_legacy_max_pool_rejects_an_indices_output_before_opset_eight(
    tmp_path: Path,
) -> None:
    model = _pool_model("MaxPool", 6, indices=True, kernel_shape=[3])
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_legacy_average_pool_rejects_unsupported_integer_data(tmp_path: Path) -> None:
    model = _pool_model("AveragePool", 6, kernel_shape=[3])
    for entry in (model.graph.input[0], model.graph.output[0]):
        entry.type.tensor_type.elem_type = TensorProto.INT8
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_legacy_max_pool_rejects_padding_only_last_window(tmp_path: Path) -> None:
    # Old shape inference includes a final position entirely in padding, while
    # both the reference evaluator and ONNX Runtime discard it.
    model = _pool_model(
        "MaxPool",
        12,
        shape=(1, 1, 2),
        kernel_shape=[3],
        pads=[1, 1],
        strides=[3],
        ceil_mode=1,
    )
    with pytest.raises(CompileError, match="addresses a result of shape"):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("version", [1, 8, 10, 11, 12])
def test_max_pool_int8_requires_revision_12(tmp_path: Path, version: int) -> None:
    model = _pool_model("MaxPool", version, kernel_shape=[2])
    for entry in (model.graph.input[0], model.graph.output[0]):
        entry.type.tensor_type.elem_type = TensorProto.INT8
    if version < 12:
        with pytest.raises(CompileError):
            compile_onnx(model, tmp_path)
        return
    x = np.array([[[-8, -9, -3, -127]]], dtype=np.int8)
    result = compile_onnx(model, tmp_path).load().run({"x": x})
    np.testing.assert_array_equal(result["y"], [[[-8, -3, -3]]])


def test_legacy_pool_rejects_an_extra_input(tmp_path: Path) -> None:
    model = _pool_model("MaxPool", 6, kernel_shape=[3])
    model.graph.node[0].input.append("x")
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("version", [1, 9, 21, 22])
def test_global_average_pool_preserves_batch_and_channels(
    tmp_path: Path, version: int
) -> None:
    model = _pool_model("GlobalAveragePool", version, shape=(2, 3, 5, 2))
    x = np.arange(60, dtype=np.float32).reshape(2, 3, 5, 2)
    result = compile_onnx(model, tmp_path).load().run({"x": x})
    np.testing.assert_array_equal(result["y"], x.mean(axis=(2, 3), keepdims=True))


def test_global_average_pool_rejects_local_kernel(tmp_path: Path) -> None:
    model = _pool_model("GlobalAveragePool", 9, kernel_shape=[2])
    with pytest.raises(CompileError, match="kernel_shape"):
        compile_onnx(model, tmp_path)
