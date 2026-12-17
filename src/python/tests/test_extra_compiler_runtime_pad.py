from pathlib import Path
from typing import Literal

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError


def _model(
    mode: str,
    shape: tuple[int, ...],
    output: tuple[int, ...],
    axes_count: int | None = None,
    axes_type: int = TensorProto.INT64,
) -> ModelProto:
    count = len(shape) if axes_count is None else axes_count
    inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, shape),
        helper.make_tensor_value_info("pads", TensorProto.INT64, [2 * count]),
    ]
    if mode == "constant":
        inputs.append(helper.make_tensor_value_info("value", TensorProto.FLOAT, []))
    operands = [entry.name for entry in inputs]
    if axes_count is not None:
        inputs.append(helper.make_tensor_value_info("axes", axes_type, [count]))
        if mode != "constant":
            operands.append("")
        operands.append("axes")
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("Pad", operands, ["y"], mode=mode)],
            "border",
            inputs,
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, output)],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )


@pytest.mark.parametrize("mode", ["constant", "reflect", "wrap", "edge"])
def test_padding_follows_the_runtime_axes_and_offsets(
    tmp_path: Path, mode: Literal["constant", "reflect", "wrap", "edge"]
) -> None:
    model = _model(mode, (3, 4), (5, 7), 2, TensorProto.INT32)
    native = compile_onnx(model, tmp_path).load()
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    for axes, pads, widths in (
        ([0, 1], [1, 1, 1, 2], ((1, 1), (1, 2))),
        ([-1, 0], [2, 0, 1, 2], ((0, 2), (2, 1))),
    ):
        feeds = {
            "x": x,
            "pads": np.array(pads, dtype=np.int64),
            "axes": np.array(axes, dtype=np.int32),
        }
        if mode == "constant":
            feeds["value"] = np.array(-7.0, dtype=np.float32)
            expected = np.pad(x, widths, mode="constant", constant_values=-7)
        else:
            expected = np.pad(x, widths, mode=mode)
        np.testing.assert_array_equal(native.run(feeds)["y"], expected)


@pytest.mark.parametrize("constant_pads", [False, True])
def test_pad_crops_before_wrapping(tmp_path: Path, constant_pads: bool) -> None:
    model = _model("wrap", (5,), (6,))
    x = np.arange(5, dtype=np.float32)
    pads = np.array([-1, 2], dtype=np.int64)
    if constant_pads:
        model.graph.initializer.append(numpy_helper.from_array(pads, "pads"))
    feeds = {"x": x} if constant_pads else {"x": x, "pads": pads}
    result = compile_onnx(model, tmp_path).load().run(feeds)
    np.testing.assert_array_equal(result["y"], np.pad(x[1:], (0, 2), mode="wrap"))


def test_pad_validates_omitted_axes_and_extreme_pads(tmp_path: Path) -> None:
    model = _model("edge", (3, 4), (3, 6), 1)
    native = compile_onnx(model, tmp_path).load()
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    for axis, pads in (
        (0, [0, 2]),
        (2, [1, 1]),
        (1, [1, 2]),
        (1, [-4, 6]),
        (1, [-(2**63), 0]),
        (1, [2**63 - 1, 2**63 - 1]),
    ):
        with pytest.raises(HarnessError, match="status 1"):
            native.run(
                {
                    "x": x,
                    "axes": np.array([axis], dtype=np.int64),
                    "pads": np.array(pads, dtype=np.int64),
                }
            )


def test_pad_rejects_repeated_axes_even_with_constant_pads(tmp_path: Path) -> None:
    model = _model("reflect", (3, 4), (3, 4), 2)
    model.graph.initializer.append(
        numpy_helper.from_array(np.zeros(4, dtype=np.int64), "pads")
    )
    native = compile_onnx(model, tmp_path).load()
    with pytest.raises(HarnessError, match="status 1"):
        native.run(
            {
                "x": np.zeros((3, 4), dtype=np.float32),
                "axes": np.array([-2, 0], dtype=np.int64),
            }
        )


def test_constant_mode_can_fill_a_fully_cropped_tensor(tmp_path: Path) -> None:
    model = _model("constant", (2, 3), (4, 5))
    native = compile_onnx(model, tmp_path).load()
    out = native.run(
        {
            "x": np.arange(6, dtype=np.float32).reshape(2, 3),
            "pads": np.array([-2, -3, 4, 5], dtype=np.int64),
            "value": np.array(11, dtype=np.float32),
        }
    )
    np.testing.assert_array_equal(out["y"], np.full((4, 5), 11))


def test_pad_requires_two_values_per_axis(tmp_path: Path) -> None:
    model = _model("edge", (3, 4), (4, 5))
    model.graph.input[1].type.tensor_type.shape.dim[0].dim_value = 3
    with pytest.raises(CompileError, match="two"):
        compile_onnx(model, tmp_path)


def test_fixed_pad_axes_must_cover_changed_extents(tmp_path: Path) -> None:
    model = _model("constant", (3, 4), (5, 4), 1)
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([1], dtype=np.int64), "axes")
    )
    with pytest.raises(CompileError, match="axes"):
        compile_onnx(model, tmp_path)
