from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, ValueInfoProto, helper

from fnnx.extras.compilers.c import CompileError, compile_onnx
from fnnx.extras.compilers.c.errors import HarnessError


def _tensor(name: str, *dims: int | str) -> ValueInfoProto:
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, list(dims))


def _coupled(length: int | str, width: int | str = 3) -> ModelProto:
    body = helper.make_graph(
        [
            helper.make_node("Sub", ["a", "sample"], ["new_b"]),
            helper.make_node("Add", ["b", "sample"], ["new_a"]),
        ],
        "swap",
        [_tensor(name, width) for name in ("a", "b", "sample")],
        [_tensor(name, width) for name in ("new_a", "new_b", "a")],
    )
    scan = helper.make_node(
        "Scan",
        ["s", "t", "x"],
        ["left", "right", "ys"],
        num_scan_inputs=1,
        body=body,
        scan_output_directions=[1],
    )
    return helper.make_model(
        helper.make_graph(
            [scan],
            "coupled",
            [_tensor("s", width), _tensor("t", width), _tensor("x", length, width)],
            [
                _tensor("left", width),
                _tensor("right", width),
                _tensor("ys", length, width),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 16)],
    )


def test_single_step_binds_nonleading_frames_and_states_without_scratch(
    tmp_path: Path,
) -> None:
    model = _coupled(1)
    scan = model.graph.node[0]
    for key in ("scan_input_axes", "scan_output_axes"):
        scan.attribute.append(helper.make_attribute(key, [1]))
    model.graph.input[-1].CopyFrom(_tensor("x", 3, 1))
    model.graph.output[-1].CopyFrom(_tensor("ys", 3, 1))
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["arena_bytes"] == 0
    s, t, x = np.arange(9, dtype=np.float32).reshape(3, 3)
    actual = result.load().run({"s": s, "t": t, "x": x[:, None]})
    np.testing.assert_array_equal(actual["left"], t + x)
    np.testing.assert_array_equal(actual["right"], s - x)
    np.testing.assert_array_equal(actual["ys"], s[:, None])


def test_native_scan_state_reads_precede_all_writes(tmp_path: Path) -> None:
    result = compile_onnx(
        _coupled("time", "width"), tmp_path, runtime_dims={"time": 9, "width": 4}
    )
    # Contiguous frames are views. Only the two alternate states need storage.
    assert result.report["memory"]["arena_bytes"] == 2 * 4 * 4
    compiled = result.load()
    for length, width in ((9, 4), (1, 1), (6, 3), (2, 1), (8, 4)):
        s = np.arange(width, dtype=np.float32) - 7
        t = 4 - s
        values = np.arange(length * width, dtype=np.float32).reshape(length, width)
        previous = []
        left, right = s.copy(), t.copy()
        for value in values:
            previous.append(left)
            left, right = right + value, left - value
        out = compiled.run({"s": s, "t": t, "x": values})
        np.testing.assert_array_equal(out["left"], left)
        np.testing.assert_array_equal(out["right"], right)
        np.testing.assert_array_equal(out["ys"], previous[::-1])
        np.testing.assert_array_equal(s, np.arange(width) - 7)
        np.testing.assert_array_equal(t, 11 - np.arange(width))
    for length in (0, 10):
        with pytest.raises(HarnessError):
            compiled.run({"s": s, "t": t, "x": np.empty((length, width), np.float32)})


@pytest.mark.parametrize(("length", "width"), [(0, 3), (0, 0), (4, 0)])
def test_empty_scan_shapes(tmp_path: Path, length: int, width: int) -> None:
    compiled = compile_onnx(_coupled(length, width), tmp_path).load()
    s = np.full(width, 2, dtype=np.float32)
    t = np.full(width, 7, dtype=np.float32)
    inputs = {"s": s, "t": t, "x": np.empty((length, width), np.float32)}
    actual = compiled.run(inputs)
    np.testing.assert_array_equal(actual["left"], s)
    np.testing.assert_array_equal(actual["right"], t)
    assert actual["ys"].shape == (length, width)


def test_nested_scans_bind_their_own_frames_and_capture(tmp_path: Path) -> None:
    inner = helper.make_graph(
        [helper.make_node("Add", ["cell", "offset"], ["result"])],
        "inner",
        [_tensor("cell", 2)],
        [_tensor("result", 2)],
    )
    outer = helper.make_graph(
        [
            helper.make_node("Neg", ["bias"], ["offset"]),
            helper.make_node(
                "Scan",
                ["row"],
                ["mapped"],
                num_scan_inputs=1,
                body=inner,
                scan_input_axes=[1],
                scan_input_directions=[1],
            ),
        ],
        "outer",
        [_tensor("row", 2, 3)],
        [_tensor("mapped", 3, 2)],
    )
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Scan",
                    ["data"],
                    ["out"],
                    num_scan_inputs=1,
                    body=outer,
                    scan_input_axes=[1],
                    scan_output_axes=[-1],
                )
            ],
            "nested",
            [_tensor("data", 2, 4, 3), _tensor("bias", 2)],
            [_tensor("out", 3, 2, 4)],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    native = compile_onnx(model, tmp_path).load()
    for start in (2, 97):
        data = np.arange(start, start + 24, dtype=np.float32).reshape(2, 4, 3)
        bias = np.array([4, -5], dtype=np.float32)
        out = native.run({"data": data, "bias": bias})
        expected = (data[:, :, ::-1] - bias[:, None, None]).transpose(2, 0, 1)
        np.testing.assert_array_equal(out["out"], expected)


@pytest.mark.parametrize(
    "error",
    [
        "input_type",
        "output_type",
        "body_input_size",
        "body_arity",
        "bad_axis",
        "extra_axis",
        "early_negative_axis",
        "bad_direction",
        "axis_type",
        "unknown_attribute",
        "duplicate_attribute",
        "bad_count",
        "duplicate_input",
        "output_width",
        "wrong_steps",
        "alias_shape",
        "capture_output",
        "redefine_input",
    ],
)
def test_malformed_scan_refuses_to_write_artifact(tmp_path: Path, error: str) -> None:
    model = _coupled(5)
    node = model.graph.node[0]
    attrs = {a.name: a for a in node.attribute}
    body = attrs["body"].g
    if error == "input_type":
        body.input[-1].type.tensor_type.elem_type = TensorProto.INT32
    elif error == "output_type":
        model.graph.output[-1].type.tensor_type.elem_type = TensorProto.INT32
    elif error == "body_input_size":
        body.input[-1].type.tensor_type.shape.dim[0].dim_value = 7
    elif error == "body_arity":
        del body.output[-1]
    elif error == "bad_axis":
        node.attribute.append(helper.make_attribute("scan_output_axes", [-3]))
    elif error == "extra_axis":
        node.attribute.append(helper.make_attribute("scan_input_axes", [0, 0]))
    elif error == "early_negative_axis":
        model.opset_import[0].version = 9
        node.attribute.append(helper.make_attribute("scan_input_axes", [-2]))
    elif error == "bad_direction":
        attrs["scan_output_directions"].ints[0] = -1
    elif error == "axis_type":
        node.attribute.append(helper.make_attribute("scan_input_axes", 0))
    elif error == "unknown_attribute":
        node.attribute.append(helper.make_attribute("directions", [0]))
    elif error == "duplicate_attribute":
        node.attribute.append(helper.make_attribute("num_scan_inputs", 1))
    elif error == "bad_count":
        attrs["num_scan_inputs"].i = 0
    elif error == "duplicate_input":
        body.input[1].name = "a"
    elif error == "output_width":
        model.graph.output[-1].type.tensor_type.shape.dim[1].dim_value = 4
    elif error == "alias_shape":
        body.output[-1].type.tensor_type.shape.dim[0].dim_value = 4
    elif error == "capture_output":
        body.node[0].input[0] = "left"
    elif error == "redefine_input":
        body.node[0].output[0] = "a"
    elif error == "wrong_steps":
        model.graph.output[-1].type.tensor_type.shape.dim[0].dim_value = 6
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
    assert not list(tmp_path.iterdir())


def test_scan_intermediate_uses_captured_shape_constants(tmp_path: Path) -> None:
    body = helper.make_graph(
        [
            helper.make_node("Sub", ["v", "bias"], ["centered"]),
            helper.make_node("Unsqueeze", ["centered", "axes"], ["column"]),
        ],
        "make_column",
        [_tensor("v", 2)],
        [helper.make_tensor_value_info("column", TensorProto.FLOAT, None)],
    )
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Scan", ["values"], ["matrix"], body=body, num_scan_inputs=1
                ),
                helper.make_node("Transpose", ["matrix"], ["out"], perm=[2, 1, 0]),
            ],
            "columns",
            [_tensor("values", 5, 2), _tensor("bias", 2)],
            [_tensor("out", 1, 2, 5)],
            initializer=[helper.make_tensor("axes", TensorProto.INT64, [1], [-1])],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    compiled = compile_onnx(model, tmp_path / "good").load()
    values = np.arange(10, dtype=np.float32).reshape(5, 2)
    for bias in (np.array([2, 4], np.float32), np.array([7, 3], np.float32)):
        actual = compiled.run({"values": values, "bias": bias})
        np.testing.assert_array_equal(actual["out"], (values - bias).T[None, ...])

    # The unshaped intermediate has no proven frame layout for a runtime axis.
    del model.graph.initializer[:]
    model.graph.input.append(
        helper.make_tensor_value_info("axes", TensorProto.INT64, [1])
    )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path / "unknown")
