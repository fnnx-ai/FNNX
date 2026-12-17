from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto as T, defs, helper, numpy_helper

from fnnx.extras.compilers.c import CompileError, HarnessError, compile_onnx

_LAYERS = {"GRU": 3, "RNN": 1, "LSTM": 4}


def _inputs(op: str, directions: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(2160)
    hidden = 3
    units = hidden * _LAYERS[op]
    inputs: dict[str, np.ndarray] = {
        "X": rng.normal(size=(4, 2, 2)),
        "W": rng.normal(size=(directions, units, 2)),
        "R": rng.normal(size=(directions, units, hidden)),
        "bias": rng.normal(size=(directions, units * 2)),
        "lengths": np.array([4, 2], np.int32),
        "H": rng.normal(size=(directions, 2, hidden)),
    }
    if op == "LSTM":
        inputs["C"] = rng.normal(size=(directions, 2, hidden))
        inputs["P"] = rng.normal(size=(directions, hidden * 3))
    return inputs


def _model(
    op: str,
    version: int,
    feeds: dict[str, np.ndarray],
    *,
    outputs: list[str] | None = None,
    **attrs: int | str | list[str],
) -> ModelProto:
    names = (
        outputs
        if outputs is not None
        else (["Y", "Y_h", "Y_c"] if op == "LSTM" else ["Y", "Y_h"])
    )
    node = helper.make_node(op, list(feeds), names)
    node.attribute.extend(helper.make_attribute(k, v) for k, v in attrs.items())
    inputs = [
        helper.make_tensor_value_info(
            name, helper.np_dtype_to_tensor_dtype(value.dtype), value.shape
        )
        for name, value in feeds.items()
    ]
    return helper.make_model(
        helper.make_graph(
            [node],
            "legacy_layer",
            inputs,
            [helper.make_empty_tensor_value_info(name) for name in names if name],
        ),
        opset_imports=[helper.make_opsetid("", version)],
    )


def _expected(
    op: str, version: int, inputs: dict[str, np.ndarray], direction: str, linear: bool
) -> dict[str, np.ndarray]:
    def sigmoid(x: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-x))

    steps, batch, _ = inputs["X"].shape
    nd, _, hidden = inputs["H"].shape
    outputs = {
        "Y": np.zeros((steps, nd, batch, hidden)),
        "Y_h": np.empty_like(inputs["H"]),
    }
    if op == "LSTM":
        outputs["Y_c"] = np.empty_like(inputs["C"])
    for d in range(nd):
        w = inputs["W"][d].reshape(-1, hidden, 2)
        r = inputs["R"][d].reshape(-1, hidden, hidden)
        # Revisions before 7 specify H @ R for each gate, later ones H @ R.T.
        if version < 7:
            r = r.transpose(0, 2, 1)
        wb, rb = inputs["bias"][d].reshape(2, -1, hidden)
        for item, length in enumerate(inputs["lengths"]):
            h = inputs["H"][d, item]
            if op == "LSTM":
                c = inputs["C"][d, item]
                pi, po, pf = np.split(inputs["P"][d], 3)
            for i in range(length):
                step = length - 1 - i if d == 1 or direction == "reverse" else i
                projected = w @ inputs["X"][step, item] + wb
                recurrent = r @ h + rb
                gates = projected + recurrent
                if op == "GRU":
                    update, reset = sigmoid(gates[:2])
                    carry = (
                        reset * recurrent[2] if linear else r[2] @ (reset * h) + rb[2]
                    )
                    h = (1 - update) * np.tanh(projected[2] + carry) + update * h
                elif op == "LSTM":
                    c = sigmoid(gates[2] + pf * c) * c + sigmoid(
                        gates[0] + pi * c
                    ) * np.tanh(gates[3])
                    h = sigmoid(gates[1] + po * c) * np.tanh(c)
                else:
                    h = np.tanh(gates[0])
                outputs["Y"][step, d, item] = h
            outputs["Y_h"][d, item] = h
            if op == "LSTM":
                outputs["Y_c"][d, item] = c
    return outputs


@pytest.mark.parametrize("op", _LAYERS)
@pytest.mark.parametrize("version", [1, 3, 6, 7, 13, 14, 21])
@pytest.mark.parametrize("direction", ["reverse", "bidirectional"])
def test_versioned_recurrence(
    tmp_path: Path, op: str, version: int, direction: str
) -> None:
    inputs = _inputs(op, 2 if direction == "bidirectional" else 1)
    attrs: dict[str, int | str] = {"direction": direction}
    if version < 7:
        attrs["output_sequence"] = 1
    linear = op == "GRU" and version >= 3 and direction == "bidirectional"
    if linear:
        attrs["linear_before_reset"] = 1
    model = _model(op, version, inputs, outputs=None, **attrs)
    native = compile_onnx(model, tmp_path).load()
    for _ in range(2):
        actual = native.run(inputs)
        for name, value in _expected(op, version, inputs, direction, linear).items():
            np.testing.assert_allclose(actual[name], value, rtol=1e-12, atol=1e-12)
        inputs["X"] = -inputs["X"]
    inputs["lengths"][0] = 5
    with pytest.raises(HarnessError, match="status 1"):
        native.run(inputs)


@pytest.mark.parametrize("op", _LAYERS)
@pytest.mark.parametrize("version", [1, 3, 7, 14])
def test_only_final_hidden_with_constant_inputs(
    tmp_path: Path, op: str, version: int
) -> None:
    inputs = _inputs(op, 1)
    model = _model(op, version, inputs, outputs=["", "Y_h"], hidden_size=3)
    model.graph.initializer.extend(
        numpy_helper.from_array(v, k) for k, v in inputs.items()
    )
    del model.graph.input[:]
    actual = compile_onnx(model, tmp_path).load().run()["Y_h"]
    expected = _expected(op, version, inputs, "forward", False)["Y_h"]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("op", "version", "outputs", "attrs"),
    [
        ("RNN", 1, ["", "Y_h"], {"output_sequence": 1}),
        ("LSTM", 3, ["Y", "Y_h"], {"output_sequence": 2}),
        ("GRU", 1, ["Y"], {}),
        ("GRU", 1, ["Y", ""], {}),
        ("GRU", 1, ["Y", "Y_h"], {"linear_before_reset": 1}),
        ("GRU", 3, ["Y", "Y_h"], {"layout": 0}),
        ("LSTM", 7, ["Y"], {"output_sequence": 1}),
        ("RNN", 13, ["Y"], {"layout": 1}),
        ("RNN", 14, ["Y", "Y_h", "extra"], {}),
        ("LSTM", 14, ["Y"], {"direction": "sideways"}),
        ("GRU", 14, ["Y"], {"hidden_size": 4}),
    ],
)
def test_invalid_legacy_modes(
    tmp_path: Path,
    op: str,
    version: int,
    outputs: list[str],
    attrs: dict[str, int | str],
) -> None:
    with pytest.raises(CompileError):
        compile_onnx(
            _model(op, version, _inputs(op, 1), outputs=outputs, **attrs), tmp_path
        )


@pytest.mark.parametrize("fault", ["shape", "weight", "dtype", "lengths"])
def test_legacy_recurrent_layout_checks(tmp_path: Path, fault: str) -> None:
    inputs = _inputs("GRU", 1)
    if fault == "weight":
        inputs["W"] = inputs["W"][:, :7, :]
    if fault == "dtype":
        inputs["bias"] = inputs["bias"].astype(np.float32)
    if fault == "lengths":
        inputs["lengths"] = inputs["lengths"].astype(np.int64)
    model = _model("GRU", 1, inputs)
    if fault == "shape":
        model.graph.output[0].CopyFrom(
            helper.make_tensor_value_info("Y", T.DOUBLE, [4, 1, 1, 3])
        )
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize(
    ("op", "version"), [("RNN", 7), ("RNN", 14), ("RNN", 22), ("GRU", 22), ("LSTM", 22)]
)
def test_reverse_constant_layer_keeps_its_direction(
    tmp_path: Path, op: str, version: int
) -> None:
    if version > defs.onnx_opset_version():
        pytest.skip("ONNX opset 22 required")
    values = _inputs(op, 1)
    feeds = {k: values[k] for k in ("X", "W", "R")}
    model = _model(
        op, version, feeds, outputs=["Y", "Y_h"], direction="reverse", hidden_size=3
    )
    model.graph.initializer.extend(
        numpy_helper.from_array(v, k) for k, v in feeds.items()
    )
    del model.graph.input[:]
    for k in values.keys() - feeds.keys():
        values[k].fill(4 if k == "lengths" else 0)
    actual = compile_onnx(model, tmp_path).load().run()
    expected = _expected(op, version, values, "reverse", False)
    for name in actual:
        np.testing.assert_allclose(actual[name], expected[name], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("op", "version"), [("RNN", 1), ("LSTM", 3), ("GRU", 3), ("GRU", 7), ("RNN", 14)]
)
def test_bound_time_axis_in_legacy_layer(tmp_path: Path, op: str, version: int) -> None:
    inputs = _inputs(op, 1)
    model = _model(op, version, inputs, direction="reverse")
    model.graph.input[0].type.tensor_type.shape.dim[0].dim_param = "steps"
    compiled = compile_onnx(model, tmp_path, runtime_dims={"steps": 4}).load()
    for steps in (4, 1, 3):
        data = {
            **inputs,
            "X": inputs["X"][:steps],
            "lengths": np.minimum(inputs["lengths"], steps),
        }
        actual = compiled.run(data)
        for name, value in _expected(op, version, data, "reverse", False).items():
            np.testing.assert_allclose(actual[name], value, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("activation", ["Elu", "Softplus"])
@pytest.mark.parametrize("version", [1, 7, 14, 22])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_recurrent_activation_extremes(
    tmp_path: Path, activation: str, version: int, dtype: type[np.floating]
) -> None:
    if defs.onnx_opset_version() < version:
        pytest.skip(f"ONNX opset {version} required")
    x = np.array([-1000.0, -40.0, -1e-20, 0.0, 1000.0], dtype=dtype)
    feeds = {
        "X": x.reshape(1, -1, 1),
        "W": np.ones((1, 1, 1), dtype=dtype),
        "R": np.zeros((1, 1, 1), dtype=dtype),
    }
    model = _model("RNN", version, feeds, hidden_size=1, activations=[activation])
    y = compile_onnx(model, tmp_path).load().run(feeds)["Y"][0, 0, :, 0]
    if activation == "Softplus":
        expected = np.logaddexp(x, 0)
    else:
        expected = x.copy()
        expected[x < 0] = np.expm1(x[x < 0])
    np.testing.assert_allclose(y, expected, rtol=2 * float(np.finfo(dtype).eps), atol=0)
