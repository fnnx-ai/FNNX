from __future__ import annotations

from pathlib import Path

import pytest

from fnnx.extras.compilers.c.errors import HarnessError

pytest.importorskip("onnx")
np = pytest.importorskip("numpy")

from fnnx.extras.compilers.c import compile_onnx  # noqa: E402
from onnx import ModelProto, TensorProto, helper  # noqa: E402
from onnx.reference import ReferenceEvaluator  # noqa: E402


def _mel(bands: int, rows: int, edge: int, result: int) -> ModelProto:
    names = ["bands", "size", "rate", "lo", "hi"]
    inputs = [
        helper.make_tensor_value_info(name, dtype, [])
        for name, dtype in zip(names, [TensorProto.INT64] * 3 + [edge] * 2, strict=True)
    ]
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("MelWeightMatrix", names, ["y"], output_datatype=result)],
            "bank",
            inputs,
            [helper.make_tensor_value_info("y", result, [rows, bands])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
    )


@pytest.mark.parametrize(("bands", "rows"), [(5, 65), (32, 257), (12, 4)])
@pytest.mark.parametrize("dtype", [TensorProto.FLOAT, TensorProto.DOUBLE])
def test_mel_reference_spacing(
    tmp_path: Path, bands: int, rows: int, dtype: int
) -> None:
    """Spacing is unspecified. Follow ONNX's bands + 2 convention, including collapsed triangles."""
    model = _mel(bands, rows, dtype, dtype)
    compiled = compile_onnx(model, tmp_path).load()
    reference = ReferenceEvaluator(model)
    edge = helper.tensor_dtype_to_np_dtype(dtype)
    for size, rate, lo, hi in (
        (2 * rows - 2, 16000, 0, 8000),
        (2 * rows - 1, 44100, 200, 19000),
        (2 * rows - 2, 8000, 123, 435),
    ):
        feeds = {
            "bands": np.array(bands, dtype=np.int64),
            "size": np.array(size, dtype=np.int64),
            "rate": np.array(rate, dtype=np.int64),
            "lo": np.array(lo, dtype=edge),
            "hi": np.array(hi, dtype=edge),
        }
        expected = reference.run(None, feeds)
        assert isinstance(expected, list)
        actual = compiled.run(feeds)["y"]
        np.testing.assert_array_equal(actual, expected[0])
        np.testing.assert_array_equal(actual.max(axis=0), np.ones(bands))


def test_mel_rejects_mismatches_and_invalid_spectra(tmp_path: Path) -> None:
    compiled = compile_onnx(
        _mel(4, 17, TensorProto.DOUBLE, TensorProto.FLOAT), tmp_path
    ).load()
    values = {"bands": 4, "size": 32, "rate": 22050, "lo": 100.0, "hi": 8000.0}
    for name, replacement in (
        ("bands", 3),
        ("size", 31),
        ("rate", 0),
        ("lo", -2.0),
        ("hi", 12000.0),
        ("lo", 8100.0),
        ("hi", np.nan),
        ("lo", np.inf),
    ):
        feeds = {
            key: np.asarray(value)
            for key, value in (values | {name: replacement}).items()
        }
        with pytest.raises(HarnessError, match="status 1"):
            compiled.run(feeds)
