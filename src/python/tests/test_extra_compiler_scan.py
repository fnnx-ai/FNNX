from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import (
    ModelProto,
    TensorProto,
    ValueInfoProto,
    checker,
    defs,
    helper,
    numpy_helper,
)

from fnnx.extras.compilers.c import CompileError, compile_onnx


def _float(name: str, *dims: int) -> ValueInfoProto:
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, list(dims))


def _paired_scan(length: int, opset: int) -> ModelProto:
    body = helper.make_graph(
        [
            helper.make_node("Add", ["s", "a"], ["running"]),
            helper.make_node("Sub", ["t", "b"], ["diff"]),
            helper.make_node("Add", ["running", "bias"], ["biased"]),
            helper.make_node("Mul", ["diff", "scale"], ["scaled"]),
        ],
        "step",
        [_float(name, 2) for name in ("s", "t", "a", "b")],
        [_float(name, 2) for name in ("running", "diff", "biased", "scaled")],
        initializer=[
            numpy_helper.from_array(np.array(-0.25, dtype=np.float32), "scale")
        ],
    )
    last = -1 if opset >= 11 else 1
    scan = helper.make_node(
        "Scan",
        ["scan_0", "seed", "x", "z"],
        ["left", "right", "ys", "yt"],
        body=body,
        num_scan_inputs=2,
        scan_input_axes=[last, 0],
        scan_input_directions=[1, 0],
        scan_output_axes=[last, 0],
        scan_output_directions=[0, 1],
    )
    return helper.make_model(
        helper.make_graph(
            [scan],
            "pair",
            [
                _float("scan_0", 2),
                _float("seed", 2),
                _float("x", 2, length),
                _float("z", length, 2),
                _float("bias", 2),
            ],
            [
                _float("left", 2),
                _float("right", 2),
                _float("ys", 2, length),
                _float("yt", length, 2),
            ],
        ),
        opset_imports=[helper.make_opsetid("", opset)],
    )


@pytest.mark.parametrize("opset", range(9, defs.onnx_opset_version() + 1))
@pytest.mark.parametrize("length", [1, 3, 7])
def test_scan_axes_directions_and_captures(
    tmp_path: Path, length: int, opset: int
) -> None:
    model = _paired_scan(length, opset)
    checker.check_model(model, full_check=True)
    native = compile_onnx(model, tmp_path).load()
    rng = np.random.default_rng(591)
    for _ in range(2):
        x = rng.integers(-4, 5, size=(2, length)).astype(np.float32)
        z = rng.integers(-8, 9, size=(length, 2)).astype(np.float32)
        s, t, bias = rng.integers(-7, 8, size=(3, 2)).astype(np.float32)
        outputs = native.run({"scan_0": s, "seed": t, "x": x, "z": z, "bias": bias})
        left = s[:, None] + np.cumsum(x[:, ::-1], axis=1)
        right = t - np.cumsum(z, axis=0)
        np.testing.assert_array_equal(outputs["left"], left[:, -1])
        np.testing.assert_array_equal(outputs["right"], right[-1])
        np.testing.assert_array_equal(outputs["ys"], left + bias[:, None])
        np.testing.assert_array_equal(outputs["yt"], right[::-1] * -0.25)


def _scalar_scan(length: int) -> ModelProto:
    body = helper.make_graph(
        [helper.make_node("Sub", ["v", "s"], ["u"])],
        "update",
        [_float("s"), _float("v")],
        [_float("u")],
    )
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Scan", ["init", "x"], ["y"], body=body, num_scan_inputs=1
                )
            ],
            "fold",
            [_float("init"), _float("x", length)],
            [_float("y")],
        ),
        opset_imports=[helper.make_opsetid("", 9)],
    )


def test_scan_is_unavailable_before_opset_eight(tmp_path: Path) -> None:
    model = _scalar_scan(3)
    model.opset_import[0].version = 7
    with pytest.raises(checker.ValidationError, match="Scan"):
        checker.check_model(model)
    with pytest.raises(CompileError, match="Scan"):
        compile_onnx(model, tmp_path)


def test_state_only_scalar_scan(tmp_path: Path) -> None:
    native = compile_onnx(_scalar_scan(4), tmp_path).load()
    x = np.array([3, -1, 6, 8], dtype=np.float32)
    init = np.array(2, dtype=np.float32)
    actual = native.run({"init": init, "x": x})["y"]
    expected = init
    for v in x:
        expected = v - expected
    np.testing.assert_array_equal(actual, expected)


def test_zero_and_long_scans_keep_one_fixed_size_body(tmp_path: Path) -> None:
    sizes = []
    for length in (0, 2, 1_000_000):
        result = compile_onnx(_scalar_scan(length), tmp_path / str(length))
        header = result.header_path.read_text()
        assert header.count(" fold_scan_index = 0;") == 1
        assert result.report["memory"]["arena_bytes"] == 4
        sizes.append(len(header))
        feeds = {
            "init": np.array(3, dtype=np.float32),
            "x": np.arange(length, dtype=np.float32),
        }
        # The recurrence subtracts and restores the initial value on each pair.
        np.testing.assert_array_equal(result.load().run(feeds)["y"], 3 + length // 2)
    assert max(sizes) - min(sizes) < 256


def test_scan_rejects_a_growing_state(tmp_path: Path) -> None:
    body = helper.make_graph(
        [helper.make_node("Concat", ["s", "v"], ["u"], axis=0)],
        "grow",
        [_float("s", 1), _float("v", 1)],
        [helper.make_tensor_value_info("u", TensorProto.FLOAT, None)],
    )
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Scan", ["init", "x"], ["y"], body=body, num_scan_inputs=1
                )
            ],
            "growth",
            [_float("init", 1), _float("x", 3, 1)],
            [_float("y", 4)],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )
    with pytest.raises(CompileError, match="Scan"):
        compile_onnx(model, tmp_path)


def test_scan_rejects_unequal_sequence_lengths(tmp_path: Path) -> None:
    model = _paired_scan(3, min(23, defs.onnx_opset_version()))
    model.graph.input[3].type.tensor_type.shape.dim[0].dim_value = 4
    with pytest.raises(CompileError, match="Scan"):
        compile_onnx(model, tmp_path)


def test_scan_rejects_invalid_directions(tmp_path: Path) -> None:
    model = _paired_scan(3, min(23, defs.onnx_opset_version()))
    attrs = {a.name: a for a in model.graph.node[0].attribute}
    attrs["scan_input_directions"].ints[1] = 2
    with pytest.raises(CompileError, match="Scan"):
        compile_onnx(model, tmp_path)


def test_scan_without_state_stacks_in_reverse(tmp_path: Path) -> None:
    body = helper.make_graph(
        [helper.make_node("Sub", ["v", "offset"], ["out"])],
        "shift",
        [_float("v", 2)],
        [_float("out", 2)],
    )
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Scan",
                    ["x"],
                    ["y"],
                    body=body,
                    num_scan_inputs=1,
                    scan_output_directions=[1],
                    scan_output_axes=[1],
                )
            ],
            "map",
            [_float("x", 4, 2), _float("offset", 2)],
            [_float("y", 2, 4)],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )
    x = np.arange(8, dtype=np.float32).reshape(4, 2)
    offset = np.array([3, -6], dtype=np.float32)
    result = compile_onnx(model, tmp_path).load().run({"x": x, "offset": offset})
    np.testing.assert_array_equal(result["y"], (x[::-1] - offset).T)


def test_constant_scan_with_mixed_axes_uses_the_declared_axes(tmp_path: Path) -> None:
    model = _paired_scan(2, min(25, defs.onnx_opset_version()))
    attrs = {a.name: a for a in model.graph.node[0].attribute}
    for key in ("scan_input_directions", "scan_output_directions"):
        attrs[key].ints[:] = [0, 0]
    feeds = {
        "scan_0": np.ones(2, dtype=np.float32),
        "seed": np.zeros(2, dtype=np.float32),
        "x": np.arange(1, 5, dtype=np.float32).reshape(2, 2),
        "z": np.ones((2, 2), dtype=np.float32),
        "bias": np.ones(2, dtype=np.float32),
    }
    for name, value in feeds.items():
        model.graph.initializer.append(numpy_helper.from_array(value, name))
    del model.graph.input[:]
    outputs = compile_onnx(model, tmp_path).load().run({})
    expected = feeds["scan_0"][:, None] + np.cumsum(feeds["x"], axis=1)
    np.testing.assert_array_equal(outputs["left"], expected[:, -1])
    np.testing.assert_array_equal(outputs["ys"], expected + feeds["bias"][:, None])


def test_scan_temporary_cannot_fill_in_for_a_missing_capture(tmp_path: Path) -> None:
    model = _scalar_scan(3)
    body = next(a.g for a in model.graph.node[0].attribute if a.name == "body")
    body.node[0].input[1] = "scan_0"
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_chained_legacy_scans_do_not_duplicate_their_bodies(tmp_path: Path) -> None:
    def chained(length: int) -> ModelProto:
        model = _scalar_scan(length)
        model.opset_import[0].version = 8
        model.graph.node[0].input.insert(0, "")
        model.graph.input[0].CopyFrom(_float("init", 2))
        model.graph.input[1].CopyFrom(_float("x", 2, length))
        model.graph.output[0].CopyFrom(_float("y", 2))
        second = model.graph.node.add()
        second.CopyFrom(model.graph.node[0])
        second.input[1] = "y"
        second.output[0] = "z"
        model.graph.output.append(_float("z", 2))
        return model

    short = compile_onnx(chained(3), tmp_path / "short")
    long = compile_onnx(chained(10001), tmp_path / "long")
    assert long.report["memory"] == short.report["memory"]
    assert abs(long.header_path.stat().st_size - short.header_path.stat().st_size) < 256
    for result, length in ((short, 3), (long, 10001)):
        inputs = {
            "init": np.array([3, 5], dtype=np.float32),
            "x": np.arange(2 * length, dtype=np.float32).reshape(2, length),
        }
        actual = result.load().run(inputs)
        np.testing.assert_array_equal(
            actual["y"], inputs["x"][:, length // 2] - inputs["init"]
        )
        np.testing.assert_array_equal(actual["z"], inputs["init"])
