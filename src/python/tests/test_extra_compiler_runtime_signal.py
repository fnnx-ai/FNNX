import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx, harness
from fnnx.extras.compilers.c.errors import CompileError, HarnessError


def _dft_model(
    shape: tuple[int, ...],
    output: tuple[int, ...],
    *,
    length: bool = False,
    inverse: bool = False,
    onesided: bool = True,
) -> ModelProto:
    inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, shape),
        helper.make_tensor_value_info("axis", TensorProto.INT64, []),
    ]
    if length:
        inputs.append(helper.make_tensor_value_info("n", TensorProto.INT32, []))
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "DFT",
                    ["x", "n" if length else "", "axis"],
                    ["y"],
                    onesided=int(onesided),
                    inverse=int(inverse),
                )
            ],
            "transform",
            inputs,
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, output)],
        ),
        opset_imports=[helper.make_opsetid("", 20)],
    )


def test_dft_checks_axis_and_both_possible_real_fft_lengths(tmp_path: Path) -> None:
    model = _dft_model((3, 4, 1), (3, 3, 2), length=True)
    native = compile_onnx(model, tmp_path).load()
    x = np.arange(12, dtype=np.float32).reshape(3, 4, 1)
    for n in (4, 5):
        for axis in (1, -2):
            out = native.run(
                {"x": x, "n": np.array(n, np.int32), "axis": np.array(axis, np.int64)}
            )
            expected = np.fft.rfft(x[..., 0], n=n)
            np.testing.assert_allclose(
                out["y"], np.stack((expected.real, expected.imag), axis=-1), atol=1e-5
            )
    for axis, n in ((0, 4), (1, 3), (1, -1), (1, 6), (-1, 4), (-4, 5)):
        with pytest.raises(HarnessError, match="status 1"):
            native.run(
                {"x": x, "n": np.array(n, np.int32), "axis": np.array(axis, np.int64)}
            )


def test_dft_accepts_each_axis_that_fits_the_declared_result(tmp_path: Path) -> None:
    model = _dft_model((4, 4, 1), (4, 4, 2), length=True, onesided=False)
    native = compile_onnx(model, tmp_path).load()
    x = np.arange(16, dtype=np.float32).reshape(4, 4, 1)
    for axis in (0, -2):
        out = native.run(
            {"x": x, "n": np.array(4, np.int32), "axis": np.array(axis, np.int64)}
        )
        expected = np.fft.fft(x[..., 0], axis=0 if axis == 0 else 1)
        np.testing.assert_allclose(
            out["y"], np.stack((expected.real, expected.imag), axis=-1), atol=1e-5
        )


def test_inverse_real_transform_checks_resized_axis(tmp_path: Path) -> None:
    model = _dft_model((2, 4, 2), (2, 6, 1), inverse=True)
    native = compile_onnx(model, tmp_path).load()
    x = np.arange(16, dtype=np.float32).reshape(2, 4, 2)
    result = native.run({"x": x, "axis": np.array(-2, np.int64)})
    expected = np.fft.irfft(x[..., 0] + 1j * x[..., 1])
    np.testing.assert_allclose(result["y"][..., 0], expected, atol=1e-5)
    with pytest.raises(HarnessError, match="status 1"):
        native.run({"x": x, "axis": np.array(0, np.int64)})


def test_dft_rejects_an_impossible_declared_shape(tmp_path: Path) -> None:
    model = _dft_model((3, 4, 1), (5, 5, 2), length=True)
    with pytest.raises(CompileError, match="declared"):
        compile_onnx(model, tmp_path)


def _stft_model(
    *, window: bool = False, output: tuple[int, ...] = (2, 3, 3, 2)
) -> ModelProto:
    inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 16, 1]),
        helper.make_tensor_value_info("step", TensorProto.INT64, []),
        helper.make_tensor_value_info("length", TensorProto.INT64, []),
    ]
    if window:
        inputs.append(helper.make_tensor_value_info("window", TensorProto.FLOAT, [4]))
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "STFT", ["x", "step", "window" if window else "", "length"], ["y"]
                )
            ],
            "frames",
            inputs,
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, output)],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )


def test_stft_allows_multiple_frame_steps_and_lengths(tmp_path: Path) -> None:
    native = compile_onnx(_stft_model(), tmp_path).load()
    x = np.arange(32, dtype=np.float32).reshape(2, 16, 1)
    for step, length in ((5, 4), (6, 4), (4, 5), (5, 5)):
        output = native.run(
            {
                "x": x,
                "step": np.array(step, np.int64),
                "length": np.array(length, np.int64),
            }
        )
        frames = np.stack(
            [x[:, i * step : i * step + length, 0] for i in range(3)], axis=1
        )
        expected = np.fft.rfft(frames, axis=-1)
        np.testing.assert_allclose(
            output["y"], np.stack((expected.real, expected.imag), axis=-1), atol=1e-5
        )
    for step, length in (
        (0, 4),
        (4, 4),
        (6, 5),
        (5, 6),
        (5, 0),
        (-1, 4),
        (2**63 - 1, 4),
        (5, -(2**63)),
    ):
        with pytest.raises(HarnessError, match="status 1"):
            native.run(
                {
                    "x": x,
                    "step": np.array(step, np.int64),
                    "length": np.array(length, np.int64),
                }
            )


def test_stft_rejects_runtime_length_longer_than_window(tmp_path: Path) -> None:
    model = _stft_model(window=True)
    model.graph.initializer.append(
        numpy_helper.from_array(np.array(5, np.int64), "step")
    )
    native = compile_onnx(model, tmp_path).load()
    feeds = {
        "x": np.ones((2, 16, 1), dtype=np.float32),
        "window": np.array([1, 0, 0, 0], np.float32),
    }
    actual = native.run({**feeds, "length": np.array(4, np.int64)})
    np.testing.assert_array_equal(actual["y"][..., 0], np.ones((2, 3, 3)))
    with pytest.raises(HarnessError, match="status 1"):
        native.run({**feeds, "length": np.array(5, np.int64)})


def test_stft_rejects_impossible_requested_frame_count(tmp_path: Path) -> None:
    with pytest.raises(CompileError, match="declared"):
        compile_onnx(_stft_model(output=(2, 14, 3, 2)), tmp_path)


def test_stft_allows_a_single_frame_with_an_arbitrarily_large_step(
    tmp_path: Path,
) -> None:
    native = compile_onnx(_stft_model(output=(2, 1, 3, 2)), tmp_path).load()
    x = np.arange(32, dtype=np.float32).reshape(2, 16, 1)
    out = native.run(
        {"x": x, "step": np.array(2**63 - 1, np.int64), "length": np.array(4, np.int64)}
    )
    expected = np.fft.rfft(x[:, :4, 0])
    np.testing.assert_allclose(
        out["y"][:, 0], np.stack((expected.real, expected.imag), axis=-1), atol=1e-5
    )


def test_one_sided_transform_rejects_wrong_components(tmp_path: Path) -> None:
    dft = _dft_model((3, 4, 2), (3, 3, 2), length=True)
    inverse = _dft_model((2, 4, 1), (2, 6, 1), inverse=True)
    stft = _stft_model()
    stft.graph.input[0].type.tensor_type.shape.dim[-1].dim_value = 2
    for model in (dft, inverse, stft):
        with pytest.raises(CompileError, match="one-sided"):
            compile_onnx(model, tmp_path)


def test_transform_parameters_must_hold_one_integer(tmp_path: Path) -> None:
    model = _dft_model((2, 4, 1), (2, 3, 2), length=True)
    model.graph.input[-1].type.tensor_type.shape.dim.add().dim_value = 2
    with pytest.raises(CompileError, match="single integer"):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("length", [1, 7, 12, 16, 30, 45, 64])
@pytest.mark.parametrize("inverse", [False, True])
def test_complex_dft_dynamic_length_and_strides(
    length: int, inverse: bool, tmp_path: Path
) -> None:
    model = _dft_model(
        (2, 15, 3, 2), (2, length, 3, 2), length=True, inverse=inverse, onesided=False
    )
    native = compile_onnx(model, tmp_path).load()
    x = np.random.default_rng(42).standard_normal((2, 15, 3, 2)).astype(np.float32)
    result = native.run(x=x, n=np.array(length, np.int32), axis=np.array(1, np.int64))
    signal = x[..., 0] + 1j * x[..., 1]
    expected = (np.fft.ifft if inverse else np.fft.fft)(signal, n=length, axis=1)
    np.testing.assert_allclose(
        result["y"],
        np.stack((expected.real, expected.imag), axis=-1),
        rtol=1e-3,
        atol=1e-7,
    )
    with pytest.raises(HarnessError, match="status 1"):
        native.run(x=x, n=np.array(length + 1, np.int32), axis=np.array(1, np.int64))


def test_inverse_complex_dft_cancellation_at_signal_precision(tmp_path: Path) -> None:
    model = _dft_model((10, 3, 2), (10, 3, 2), inverse=True, onesided=False)
    x = np.zeros((10, 3, 2), np.float32)
    x[..., 0] = np.arange(10, dtype=np.float32)[:, None] * [5, 10, -20]
    actual = (
        compile_onnx(model, tmp_path).load().run(x=x, axis=np.array(0, np.int64))["y"]
    )
    expected = np.fft.ifft(x[..., 0] + 1j * x[..., 1], axis=0)
    np.testing.assert_allclose(
        actual, np.stack((expected.real, expected.imag), axis=-1), rtol=1e-3, atol=1e-7
    )


@pytest.mark.parametrize(
    ("length", "odd_workspace"), [(1, 0), (12, 3), (15, 15), (480, 15), (1024, 0)]
)
def test_complex_dft_only_allocates_the_odd_block(
    tmp_path: Path, length: int, odd_workspace: int
) -> None:
    model = _dft_model((length, 2), (length, 2), onesided=False)
    artifact = compile_onnx(model, tmp_path)
    assert artifact.report["memory"]["arena_bytes"] == 2 * odd_workspace * 4
    x = np.random.default_rng(42).standard_normal((length, 2)).astype(np.float32)
    result = artifact.load().run(x=x, axis=np.array(0, np.int64))["y"]
    expected = np.fft.fft(x[:, 0] + 1j * x[:, 1])
    np.testing.assert_allclose(
        result, np.stack((expected.real, expected.imag), axis=1), rtol=2e-5, atol=3e-5
    )


def test_dft_scratch_covers_odd_lengths_below_the_power_of_two_bound(
    tmp_path: Path,
) -> None:
    model = _dft_model((8, 2), (8, 2), onesided=False)
    for info in (model.graph.input[0], model.graph.output[0]):
        info.type.tensor_type.shape.dim[0].dim_param = "samples"
    artifact = compile_onnx(model, tmp_path, runtime_dims={"samples": 8})
    assert artifact.report["memory"]["arena_bytes"] >= 7 * 2 * 4
    native = artifact.load()
    rng = np.random.default_rng(1337)
    for length in range(1, 9):
        x = rng.normal(size=(length, 2)).astype(np.float32)
        result = native.run(x=x, axis=np.array(0, np.int64))["y"]
        expected = np.fft.fft(x[:, 0] + 1j * x[:, 1])
        np.testing.assert_allclose(
            result, np.stack((expected.real, expected.imag), axis=1), atol=1e-6
        )


@pytest.mark.parametrize("components", [1, 2])
@pytest.mark.parametrize("inverse", [False, True])
def test_large_dft_impulses_have_exact_quarter_turns(
    tmp_path: Path, components: int, inverse: bool
) -> None:
    model = _dft_model((8, components), (8, 2), onesided=False, inverse=inverse)
    x = np.zeros((8, components), np.float32)
    x[1, 0] = 2**64
    result = (
        compile_onnx(model, tmp_path).load().run(x=x, axis=np.array(0, np.int64))["y"]
    )
    expected = (np.fft.ifft if inverse else np.fft.fft)(x[:, 0])
    np.testing.assert_array_equal(
        result[::2], np.stack((expected.real, expected.imag), axis=1)[::2]
    )


def test_stft_large_impulses_have_exact_time_shift_phase(tmp_path: Path) -> None:
    native = compile_onnx(_stft_model(), tmp_path).load()
    x = np.zeros((2, 16, 1), np.float32)
    x[:, 1::5] = 2**64
    result = native.run(x=x, step=np.array(5, np.int64), length=np.array(4, np.int64))[
        "y"
    ]
    expected = np.fft.rfft(x[:, :4, 0], axis=-1)
    frame = np.stack((expected.real, expected.imag), axis=-1)
    np.testing.assert_array_equal(result, np.repeat(frame[:, None], 3, axis=1))


def test_signal_phase_recurrence_near_size_limit(tmp_path: Path) -> None:
    compiler = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        pytest.skip("requires a C compiler")
    compile_onnx(_dft_model((8, 1), (8, 2), onesided=False), tmp_path)
    source = tmp_path / "phase.c"
    source.write_text(
        """
#define TRANSFORM_IMPLEMENTATION
#include "transform.h"
int main(void) {
    size_t phase = 0;
    for (size_t i = 1; i < 80; ++i) {
        phase = transform_signal_advance(phase, SIZE_MAX - 2, SIZE_MAX);
        if (phase != SIZE_MAX - 2 * i) return 1;
    }
    return transform_signal_advance(SIZE_MAX - 1, 1, SIZE_MAX) != 0;
}
""",
        encoding="ascii",
    )
    binary = tmp_path / "phase"
    subprocess.run(
        [
            compiler,
            *harness.STRICT_FLAGS,
            "-pedantic-errors",
            str(source),
            "-lm",
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
