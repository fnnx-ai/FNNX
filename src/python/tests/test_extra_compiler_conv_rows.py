from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import CompileError, compile_onnx


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("pads", [(5, 7, 3, 7), (0, 0, 0, 0), (1, 2, 4, 0)])
def test_grouped_dilated_rows_preserve_tap_then_channel_order(
    tmp_path: Path, dtype: type[np.float32] | type[np.float64], pads: tuple[int, ...]
) -> None:
    rng = np.random.default_rng(864)
    x = rng.standard_normal((2, 4, 5, 7)).astype(dtype)
    w = rng.standard_normal((6, 2, 3, 2)).astype(dtype)
    bias = rng.standard_normal(6).astype(dtype)
    elem = helper.np_dtype_to_tensor_dtype(x.dtype)
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Conv",
                    ["x", "w", "b"],
                    ["y"],
                    group=2,
                    strides=[2, 3],
                    dilations=[2, 3],
                    pads=pads,
                )
            ],
            "rows",
            [helper.make_tensor_value_info("x", elem, x.shape)],
            [helper.make_empty_tensor_value_info("y")],
            [numpy_helper.from_array(w, "w"), numpy_helper.from_array(bias, "b")],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["arena_bytes"] == 0
    assert "remaining_position" not in result.header_path.read_text()
    actual = result.load().run(x=x)["y"]
    height = (5 + pads[0] + pads[2] - 5) // 2 + 1
    width = (7 + pads[1] + pads[3] - 4) // 3 + 1
    expected = np.empty((2, 6, height, width), dtype=dtype)
    for n, f, i, j in np.ndindex(expected.shape):
        total = dtype(bias[f])
        for u, v, c in np.ndindex(3, 2, 2):
            row, col = 2 * i + 2 * u - pads[0], 3 * j + 3 * v - pads[1]
            if 0 <= row < 5 and 0 <= col < 7:
                total = dtype(total + x[n, f // 3 * 2 + c, row, col] * w[f, c, u, v])
        expected[n, f, i, j] = total
    np.testing.assert_array_equal(actual, expected)


def test_padded_signal_never_multiplies_an_absent_sample(tmp_path: Path) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Conv", ["x", "w", "b"], ["y"], pads=[4, 4])],
            "padded",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2])],
            [helper.make_empty_tensor_value_info("y")],
            [
                numpy_helper.from_array(
                    np.full((1, 1, 2), np.inf, dtype=np.float32), "w"
                ),
                numpy_helper.from_array(np.array([-0.0], dtype=np.float32), "b"),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["weights_bytes"] == 8
    actual = result.load().run(x=np.ones((1, 1, 2), dtype=np.float32))["y"]
    expected = np.array([[[-0.0] * 3 + [np.inf] * 3 + [-0.0] * 3]], dtype=np.float32)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_runtime_width_includes_one_spatial_position(tmp_path: Path) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Conv", ["x", "w"], ["y"])],
            "signal",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, "width"])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, "width"])],
            [numpy_helper.from_array(np.full((1, 1, 1), 2.0, dtype=np.float32), "w")],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    compiled = compile_onnx(model, tmp_path, runtime_dims={"width": 5}).load()
    for width in (1, 5, 3):
        x = np.arange(width, dtype=np.float32).reshape(1, 1, width)
        np.testing.assert_array_equal(compiled.run(x=x)["y"], 2 * x)
    model.graph.node[0].attribute.append(helper.make_attribute("strides", [0]))
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path, runtime_dims={"width": 5})


@pytest.mark.parametrize("stride", [0, -2])
def test_invalid_nested_convolution_stride_fails_before_inference(
    stride: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tensor = helper.make_tensor_value_info
    shape = [1, 1, 3]
    branch = helper.make_graph(
        [helper.make_node("Conv", ["x", "w"], ["z"], name="inner", strides=[stride])],
        "branch",
        [],
        [tensor("z", TensorProto.FLOAT, shape)],
    )
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "If", ["cond"], ["y"], then_branch=branch, else_branch=branch
                )
            ],
            "outer",
            [
                tensor("x", TensorProto.FLOAT, shape),
                tensor("w", TensorProto.FLOAT, [1, 1, 1]),
                tensor("cond", TensorProto.BOOL, []),
            ],
            [tensor("y", TensorProto.FLOAT, shape)],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("Unsafe native shape inference reached")

    monkeypatch.setattr("onnx.shape_inference.infer_shapes", unexpected)
    with pytest.raises(CompileError, match="inner.*strides.*positive"):
        compile_onnx(model, tmp_path)
