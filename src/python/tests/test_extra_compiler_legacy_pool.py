from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, defs, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError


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


@pytest.mark.parametrize(
    "version", [v for v in [1, 6, 7, 9, 22] if v <= defs.onnx_opset_version()]
)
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
def test_average_pool_with_ceil_and_count_padding(tmp_path: Path, version: int) -> None:
    model = _pool_model(
        "AveragePool",
        version,
        kernel_shape=[2],
        pads=[1, 0],
        count_include_pad=1,
        strides=[2],
        ceil_mode=1,
    )
    x = np.array([[[2, 4, 8, 16]]], dtype=np.float32)
    result = compile_onnx(model, tmp_path).load().run({"x": x})
    np.testing.assert_array_equal(result["y"], [[[1, 6, 16]]])


@pytest.mark.parametrize(
    "version", [v for v in [7, 9, 10, 11, 19, 22] if v <= defs.onnx_opset_version()]
)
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
        ("AveragePool", 18, "dilations", [2]),
        ("LpPool", 11, "ceil_mode", 1),
        ("LpPool", 17, "dilations", [2]),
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


@pytest.mark.parametrize(
    "op,version",
    [
        ("MaxPool", 12),
        ("AveragePool", 10),
        ("AveragePool", 11),
        ("AveragePool", 19),
        ("LpPool", 18),
    ],
)
def test_legacy_pool_drops_padding_only_ceil_window(
    tmp_path: Path, op: str, version: int
) -> None:
    model = _pool_model(
        op,
        version,
        shape=(1, 1, 2, 4),
        indices=op == "MaxPool",
        kernel_shape=[3, 3],
        pads=[1, 0, 1, 0],
        strides=[3, 2],
        ceil_mode=1,
    )
    x = np.arange(1, 9, dtype=np.float32).reshape(1, 1, 2, 4)
    result = compile_onnx(model, tmp_path).load().run(x=x)
    regions = [x[:, :, :, start : start + 3] for start in [0, 2]]
    if op == "MaxPool":
        np.testing.assert_array_equal(result["index"], [[[[6, 7]]]])
        expected = [np.max(a) for a in regions]
    elif op == "AveragePool":
        expected = [np.mean(a) for a in regions]
    else:
        expected = [np.linalg.norm(a) for a in regions]
    np.testing.assert_allclose(result["y"], [[[expected]]], rtol=1e-6)


def test_legacy_max_pool_rejects_declared_padding_only_window(tmp_path: Path) -> None:
    model = _pool_model(
        "MaxPool",
        12,
        shape=(1, 1, 2),
        kernel_shape=[3],
        pads=[1, 1],
        strides=[3],
        ceil_mode=1,
    )
    model.graph.output[0].CopyFrom(
        helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 2])
    )
    with pytest.raises(CompileError, match="conflicts with its MaxPool layout"):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("op", ["MaxPool", "AveragePool"])
@pytest.mark.parametrize("ir_version", [1, 2])
def test_initial_ir_symmetric_pool_pads(
    tmp_path: Path, op: str, ir_version: int
) -> None:
    x = np.arange(-15, 0, dtype=np.float32).reshape(1, 1, 3, 5)
    model = _pool_model(op, ir_version, shape=x.shape, kernel_shape=[3, 2], pads=[1, 0])
    model.ir_version = ir_version
    if ir_version == 1:
        del model.opset_import[:]
    pad = np.pad(x, ((0, 0), (0, 0), (1, 1), (0, 0)), constant_values=np.nan)
    regions = np.lib.stride_tricks.sliding_window_view(pad, (3, 2), axis=(2, 3))
    reduce = np.nanmax if op == "MaxPool" else np.nanmean
    result = compile_onnx(model, tmp_path).load().run(x=x)
    np.testing.assert_allclose(result["y"], reduce(regions, axis=(-2, -1)), rtol=1e-6)


@pytest.mark.parametrize(
    "version,pads", [(1, [-1, 0]), (2, [3, 0]), (1, [1, 0, 0]), (3, [1, 0])]
)
def test_symmetric_pool_pad_rejections(
    tmp_path: Path, version: int, pads: list[int]
) -> None:
    model = _pool_model(
        "MaxPool", version, shape=(1, 1, 3, 5), kernel_shape=[3, 2], pads=pads
    )
    model.ir_version = version
    with pytest.raises(CompileError):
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


@pytest.mark.parametrize(
    "version", [v for v in [1, 9, 21, 22] if v <= defs.onnx_opset_version()]
)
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


def test_average_pool_dilation_uses_only_reachable_taps(tmp_path: Path) -> None:
    model = _pool_model(
        "AveragePool",
        19,
        shape=(1, 1, 6),
        kernel_shape=[3],
        dilations=[2],
        pads=[1, 1],
        strides=[2],
        ceil_mode=1,
        count_include_pad=1,
    )
    x = np.arange(1, 7, dtype=np.float32).reshape(1, 1, 6)
    result = compile_onnx(model, tmp_path).load().run(x=x)
    np.testing.assert_array_equal(result["y"], [[[2, 4, 5]]])


@pytest.mark.parametrize(
    ("version", "order"), [(1, 1.5), (2, 3), (10, 4), (11, 5), (18, 3), (21, 4)]
)
@pytest.mark.parametrize("op", ["GlobalLpPool", "LpPool"])
def test_legacy_lp_orders(tmp_path: Path, version: int, order: float, op: str) -> None:
    width = 4 if op == "GlobalLpPool" else 3
    model = (
        _pool_model(op, version)
        if op == "GlobalLpPool"
        else _pool_model(op, version, kernel_shape=[width])
    )
    model.graph.node[0].attribute.append(helper.make_attribute("p", order))
    x = np.array([[[-4, 3, -2, 7]]], dtype=np.float32)
    expected = np.linalg.norm(
        np.lib.stride_tricks.sliding_window_view(x, width, axis=-1), ord=order, axis=-1
    )
    result = compile_onnx(model, tmp_path).load().run(x=x)
    np.testing.assert_allclose(result["y"], expected, rtol=1e-6)


@pytest.mark.parametrize(
    ("version", "order"), [(1, 0.0), (1, float("nan")), (1, 2), (2, 1.5), (18, 0)]
)
def test_legacy_lp_requires_versioned_positive_order(
    tmp_path: Path, version: int, order: float
) -> None:
    model = _pool_model("GlobalLpPool", version)
    model.graph.node[0].attribute.append(helper.make_attribute("p", order))
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_global_max_pool_retains_each_negative_channel(tmp_path: Path) -> None:
    model = _pool_model("GlobalMaxPool", 1, shape=(2, 3, 4, 5))
    x = -np.arange(1, 121, dtype=np.float32).reshape(2, 3, 4, 5)
    result = compile_onnx(model, tmp_path).load().run(x=x)
    np.testing.assert_array_equal(result["y"], x.max(axis=(2, 3), keepdims=True))


@pytest.mark.parametrize("version", [9, 10, 11, 21])
def test_max_unpool_offsets_index_into_flat_result(
    tmp_path: Path, version: int
) -> None:
    v = helper.make_tensor_value_info
    shape = (1, 2, 2)
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "MaxUnpool", ["x", "index"], ["y"], kernel_shape=[2], strides=[2]
                )
            ],
            "unpool",
            [v("x", TensorProto.FLOAT, shape), v("index", TensorProto.INT64, shape)],
            [v("y", TensorProto.FLOAT, None)],
        ),
        opset_imports=[helper.make_opsetid("", version)],
    )
    compiled = compile_onnx(model, tmp_path).load()
    x = np.array([[[1, 2], [-3, 4]]], np.float32)
    indices = np.array([[[0, 3], [5, 6]]], np.int64)
    np.testing.assert_array_equal(
        compiled.run(x=x, index=indices)["y"], [[[1, 0, 0, 2], [0, -3, 4, 0]]]
    )
    indices[0, 1, 1] = 8
    with pytest.raises(HarnessError):
        compiled.run(x=x, index=indices)


@pytest.mark.parametrize("version", [19, 20, 21])
def test_deform_conv_fractional_offsets_mask_and_bias(
    tmp_path: Path, version: int
) -> None:
    v = helper.make_tensor_value_info
    x = np.arange(9, dtype=np.float32).reshape(1, 1, 3, 3)
    feeds = {
        "x": x,
        "w": np.array([[[[2]]]], np.float32),
        "offset": np.full((1, 2, 3, 3), 0.5, np.float32),
        "bias": np.array([3], np.float32),
        "mask": np.arange(1, 10, dtype=np.float32).reshape(x.shape),
    }
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("DeformConv", list(feeds), ["y"])],
            "deformation",
            [v(k, TensorProto.FLOAT, t.shape) for k, t in feeds.items()],
            [v("y", TensorProto.FLOAT, None)],
        ),
        opset_imports=[helper.make_opsetid("", version)],
    )
    padded = np.pad(x, ((0, 0), (0, 0), (0, 1), (0, 1)))
    samples = np.lib.stride_tricks.sliding_window_view(
        padded, (2, 2), axis=(2, 3)
    ).mean(axis=(-2, -1))
    result = compile_onnx(model, tmp_path).load().run(feeds)
    np.testing.assert_array_equal(result["y"], 2 * samples * feeds["mask"] + 3)
    model.graph.node[0].attribute.append(
        helper.make_attribute("auto_pad", "SAME_UPPER")
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path / "bad")


def test_opset_one_lp_pool_derives_intermediate_shape_and_default_order(
    tmp_path: Path,
) -> None:
    model = _pool_model("LpPool", 1, kernel_shape=[2], pads=[1, 0], strides=[2])
    model.graph.node[0].output[0] = "windows"
    model.graph.node.append(helper.make_node("GlobalLpPool", ["windows"], ["y"]))
    x = np.array([[[3, -4, 12, 100]]], np.float32)
    result = compile_onnx(model, tmp_path).load().run(x=x)
    np.testing.assert_allclose(result["y"], [[[13]]], rtol=1e-6)


@pytest.mark.parametrize("version", [1, 2])
def test_ambiguous_lp_pool_same_stride_is_rejected(
    tmp_path: Path, version: int
) -> None:
    model = _pool_model(
        "LpPool", version, kernel_shape=[3], auto_pad="SAME_UPPER", strides=[2]
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
