import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, NodeProto, TensorProto as T, defs, helper, numpy_helper

from fnnx.extras.compilers.c import CompileError, compile_bundle, compile_onnx, harness
from fnnx.extras.compilers.c.onnx.dtypes import (
    BINARY_FORMATS,
    STORAGE_TYPES,
    SUBBYTE_INTS,
    element_bits,
)

pytestmark = pytest.mark.skipif(
    not any(shutil.which(name) for name in harness.COMPILER_CANDIDATES),
    reason="no system C compiler available",
)


def _model(
    nodes: list[NodeProto], source: int, targets: dict[str, int], extent: int | str
) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            nodes,
            "conversions",
            [helper.make_tensor_value_info("x", source, [extent])],
            [
                helper.make_tensor_value_info(name, target, [extent])
                for name, target in targets.items()
            ],
        ),
        opset_imports=[helper.make_opsetid("", defs.onnx_opset_version())],
    )


@pytest.mark.parametrize("elem_type", sorted(STORAGE_TYPES))
def test_round_trip_every_encoding(elem_type: int, tmp_path: Path) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    bits = element_bits(elem_type)
    raw = np.arange(1 << bits, dtype=f"u{dtype.itemsize}")
    model = _model(
        [
            helper.make_node("Cast", ["x"], ["decoded"], to=T.FLOAT),
            helper.make_node("Cast", ["decoded"], ["y"], to=elem_type, saturate=0),
        ],
        elem_type,
        {"decoded": T.FLOAT, "y": elem_type},
        raw.size,
    )
    native = compile_onnx(model, tmp_path).load()
    x = raw.view(dtype)
    result = native.run(x=x)
    with np.errstate(invalid="ignore"):
        expected = x.astype(np.float32)
    np.testing.assert_array_equal(result["decoded"], expected)
    np.testing.assert_array_equal(np.signbit(result["decoded"]), np.signbit(expected))
    valid = ~np.isnan(expected)
    np.testing.assert_array_equal(result["y"].view(raw.dtype)[valid], raw[valid])


@pytest.mark.parametrize("elem_type", sorted(BINARY_FORMATS))
def test_rounding_at_format_boundaries(elem_type: int, tmp_path: Path) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    fmt = BINARY_FORMATS[elem_type]
    raw = np.arange(fmt.largest + 1, dtype=f"u{dtype.itemsize}")
    values = raw.view(dtype).astype(np.float64)
    midpoint = (values[1:] + values[:-1]) / 2
    inputs = np.concatenate(
        [
            np.nextafter(midpoint, 0),
            midpoint,
            np.nextafter(midpoint, np.inf),
            [0.0, np.inf, np.nan, 2 * values[-1]],
        ]
    )
    # ml_dtypes converts double via float32, so use the exact neighboring
    # encodings to distinguish values a double ULP either side of a tie.
    nearest = np.concatenate(
        [
            values[:-1],
            np.where(raw[:-1] % 2 == 0, values[:-1], values[1:]),
            values[1:],
            inputs[-4:],
        ]
    )
    x = np.concatenate([inputs, -inputs])
    rounded = np.concatenate([nearest, -nearest])
    model = _model(
        [
            helper.make_node("Cast", ["x"], ["y"], to=elem_type, saturate=0),
            helper.make_node("Cast", ["x"], ["sat"], to=elem_type, saturate=1),
        ],
        T.DOUBLE,
        {"y": elem_type, "sat": elem_type},
        x.size,
    )
    result = compile_onnx(model, tmp_path).load().run(x=x)
    for name in ("sat", "y"):
        saturate = name == "sat" and fmt.bits == 8
        target = np.clip(rounded, -values[-1], values[-1]) if saturate else rounded
        with np.errstate(invalid="ignore", over="ignore"):
            expected = target.astype(dtype)
        np.testing.assert_array_equal(
            result[name].view(raw.dtype), expected.view(raw.dtype)
        )


@pytest.mark.parametrize("elem_type", sorted(SUBBYTE_INTS))
def test_subbyte_integer_conversion_truncates_high_bits(
    elem_type: int, tmp_path: Path
) -> None:
    x = np.arange(-512, 512, dtype=np.int32)
    model = _model(
        [helper.make_node("Cast", ["x"], ["y"], to=elem_type)],
        T.INT32,
        {"y": elem_type},
        x.size,
    )
    result = compile_onnx(model, tmp_path)
    assert result.report["entrypoint"]["outputs"][0]["bytes"] == x.size
    expected = x.astype(helper.tensor_dtype_to_np_dtype(elem_type))
    np.testing.assert_array_equal(
        result.load().run(x=x)["y"].view(np.uint8), expected.view(np.uint8)
    )


def test_half_weight_and_raw_storage_are_preserved(tmp_path: Path) -> None:
    x = np.array([1.25, -2.0, 0, np.inf, np.nan, -0.0], dtype=np.float16)
    model = _model(
        [
            helper.make_node("CastLike", ["x", "w"], ["y"]),
            helper.make_node("Identity", ["w"], ["value"]),
        ],
        T.FLOAT,
        {"y": T.FLOAT16, "value": T.FLOAT16},
        x.size,
    )
    model.graph.initializer.append(numpy_helper.from_array(x, "w"))
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["weights_bytes"] == x.nbytes
    outputs = result.load().run(x=x[::-1].astype(np.float32))
    np.testing.assert_array_equal(outputs["value"].view(np.uint16), x.view(np.uint16))
    np.testing.assert_array_equal(outputs["y"], x[::-1])


def test_half_pipeline_runs_at_multiple_sizes(tmp_path: Path) -> None:
    from test_extra_compiler_bundle import _Node, _manifest_tensor, _spec, _write_bundle

    model = _model(
        [helper.make_node("Cast", ["x"], ["y"], to=T.FLOAT)],
        T.FLOAT16,
        {"y": T.FLOAT},
        "n",
    )
    bundle = _write_bundle(
        tmp_path / "convert.fnnx",
        [
            _Node(
                "convert",
                model,
                ("x",),
                ("y",),
                (_spec(["n"], "float16"),),
                (_spec(["n"]),),
            )
        ],
        [_manifest_tensor("x", ["n"], "float16")],
        [_manifest_tensor("y", ["n"])],
    )
    compiled = compile_bundle(bundle, tmp_path / "out", runtime_dims={"n": 8}).load()
    for size in (1, 8, 3):
        x = np.linspace(-1, 1, size, dtype=np.float16)
        np.testing.assert_array_equal(compiled.run(x=x)["y"], x.astype(np.float32))


def test_unsupported_arithmetic_is_rejected(tmp_path: Path) -> None:
    model = _model(
        [helper.make_node("Add", ["x", "x"], ["y"])],
        T.FLOAT16,
        {"y": T.FLOAT16},
        5,
    )
    with pytest.raises(CompileError, match="Add.*FLOAT16"):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("elem_type", sorted(STORAGE_TYPES))
def test_odd_length_constants_round_trip_bitwise(
    elem_type: int, tmp_path: Path
) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    bits = element_bits(elem_type)
    raw = np.array(
        [0, (1 << bits) - 1, 1, 1 << (bits - 1), 2], dtype=f"u{dtype.itemsize}"
    )
    graph = helper.make_graph(
        [],
        "weights",
        [],
        [helper.make_tensor_value_info("w", elem_type, [5])],
        initializer=[numpy_helper.from_array(raw.view(dtype), "w")],
    )
    result = compile_onnx(helper.make_model(graph), tmp_path)
    assert result.report["memory"]["weights_bytes"] == raw.nbytes
    np.testing.assert_array_equal(result.load().run({})["w"].view(raw.dtype), raw)


@pytest.mark.skipif(defs.onnx_opset_version() < 26, reason="BitCast requires opset 26")
@pytest.mark.parametrize("elem_type", sorted(STORAGE_TYPES))
def test_bitcast_preserves_logical_bits(elem_type: int, tmp_path: Path) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    bits = element_bits(elem_type)
    target = getattr(T, f"UINT{bits}")
    raw = np.arange(1 << bits, dtype=f"u{dtype.itemsize}")
    model = _model(
        [helper.make_node("BitCast", ["x"], ["y"], to=target)],
        elem_type,
        {"y": target},
        raw.size,
    )
    result = compile_onnx(model, tmp_path)
    assert result.report["entrypoint"]["inputs"][0]["bytes"] == raw.nbytes
    np.testing.assert_array_equal(
        result.load().run(x=raw.view(dtype))["y"].view(raw.dtype), raw
    )


@pytest.mark.skipif(defs.onnx_opset_version() < 26, reason="BitCast requires opset 26")
def test_bitcast_must_preserve_width_even_with_one_byte_storage(tmp_path: Path) -> None:
    for source, target in ((T.INT4, T.INT2), (T.UINT8, T.INT4), (T.UINT8, T.FLOAT16)):
        model = _model(
            [helper.make_node("BitCast", ["x"], ["y"], to=target)],
            source,
            {"y": target},
            3,
        )
        with pytest.raises(CompileError, match="bit width"):
            compile_onnx(model, tmp_path)
