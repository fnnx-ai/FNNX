import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, NodeProto, TensorProto as T, defs, helper, numpy_helper

from fnnx.extras.compilers.c import CompileError, compile_bundle, compile_onnx, harness
from fnnx.extras.compilers.c.onnx.dtypes import (
    BINARY_FORMATS,
    E8M0,
    HALF_TYPES,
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
        [helper.make_node("Pow", ["x", "x"], ["y"])],
        T.FLOAT16,
        {"y": T.FLOAT16},
        5,
    )
    with pytest.raises(CompileError, match="Pow.*FLOAT16"):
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
    if bits == 6:
        # BitCast-26 has no six-bit operand types, including unsigned integers.
        model = _model(
            [helper.make_node("BitCast", ["x"], ["y"], to=elem_type)],
            elem_type,
            {"y": elem_type},
            1,
        )
        with pytest.raises(CompileError):
            compile_onnx(model, tmp_path)
        return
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


def _affine_model(grid: int, scalar: int, *, saturate: int = 1) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "QuantizeLinear", ["x", "s", "z"], ["q"], axis=1, saturate=saturate
                ),
                helper.make_node("DequantizeLinear", ["q", "s", "z"], ["y"], axis=1),
            ],
            "affine",
            [
                helper.make_tensor_value_info("x", scalar, [4, 3]),
                helper.make_tensor_value_info("s", scalar, [3]),
                helper.make_tensor_value_info("z", grid, [3]),
            ],
            [
                helper.make_tensor_value_info("q", grid, [4, 3]),
                helper.make_tensor_value_info("y", scalar, [4, 3]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", defs.onnx_opset_version())],
    )


@pytest.mark.parametrize("grid", sorted(SUBBYTE_INTS))
@pytest.mark.parametrize("scalar", [T.FLOAT16, T.FLOAT])
def test_subbyte_affine_grids_shift_after_rounding(
    grid: int, scalar: int, tmp_path: Path
) -> None:
    width, signed = SUBBYTE_INTS[grid]
    low = -(1 << (width - 1)) if signed else 0
    high = low + (1 << width) - 1
    dtype = helper.tensor_dtype_to_np_dtype(scalar)
    grid_dtype = helper.tensor_dtype_to_np_dtype(grid)
    s = np.array([0.125, 3.25, 1.5], dtype=dtype)
    z = np.array([low, 1, high], dtype=grid_dtype)
    x = (
        np.array(
            [[-100, 0.5, 100], [100, 1.5, -100], [0.5, -1.5, -0.5], [2, -2.5, -1]],
            dtype=dtype,
        )
        * s
    )
    outputs = (
        compile_onnx(_affine_model(grid, scalar), tmp_path).load().run(x=x, s=s, z=z)
    )
    zero = z.astype(np.int32)
    expected = np.clip(np.rint(x / s).astype(np.int32) + zero, low, high)
    np.testing.assert_array_equal(outputs["q"].astype(np.int32), expected)
    np.testing.assert_array_equal(outputs["y"], ((expected - zero) * s).astype(dtype))


@pytest.mark.parametrize(
    "grid", sorted(t for t, fmt in BINARY_FORMATS.items() if fmt.bits <= 8)
)
@pytest.mark.parametrize("saturate", [0, 1])
def test_floating_affine_grids_keep_fractional_values(
    grid: int, saturate: int, tmp_path: Path
) -> None:
    fmt = BINARY_FORMATS[grid]
    dtype = helper.tensor_dtype_to_np_dtype(grid)
    limit = float(np.array(fmt.largest, dtype=np.uint8).view(dtype))
    x = np.array(
        [
            [0.35, 1.5, -1.75],
            [0, -0.0, 3.1],
            [1e-4, -2.75, -1],
            [limit * 2, -limit * 8, 1],
        ],
        dtype=np.float32,
    )
    s = np.array([0.25, 1.125, 1.0], dtype=np.float32)
    z = np.zeros(3, dtype=dtype)
    result = compile_onnx(_affine_model(grid, T.FLOAT, saturate=saturate), tmp_path)
    outputs = result.load().run(x=x, s=s, z=z)
    quotient = x / s
    if fmt.bits == 6:
        quotient = quotient + z
    if saturate and fmt.bits == 8:
        quotient = np.clip(quotient, -limit, limit)
    with np.errstate(over="ignore", invalid="ignore"):
        expected = quotient.astype(dtype)
    np.testing.assert_array_equal(outputs["q"].view(np.uint8), expected.view(np.uint8))
    np.testing.assert_array_equal(outputs["y"], expected.astype(np.float32) * s)


@pytest.mark.parametrize(
    "scale_type", sorted(t for t, fmt in BINARY_FORMATS.items() if fmt.bits == 16)
)
def test_matrix_product_rounds_at_the_scale_precision(
    scale_type: int, tmp_path: Path
) -> None:
    inputs = [
        helper.make_tensor_value_info("a", T.INT8, [2, 4]),
        helper.make_tensor_value_info("b", T.INT8, [4, 3]),
        helper.make_tensor_value_info("z", T.INT8, []),
        *[
            helper.make_tensor_value_info(name, scale_type, [])
            for name in ("s", "t", "u")
        ],
    ]
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "QLinearMatMul", ["a", "s", "z", "b", "t", "z", "u", "z"], ["y"]
                )
            ],
            "matrix",
            inputs,
            [helper.make_tensor_value_info("y", T.INT8, [2, 3])],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )
    native = compile_onnx(model, tmp_path).load()
    rng = np.random.default_rng(411)
    dtype = helper.tensor_dtype_to_np_dtype(scale_type)
    for _ in range(10):
        a = rng.integers(-15, 16, (2, 4), dtype=np.int8)
        b = rng.integers(-15, 16, (4, 3), dtype=np.int8)
        s, t, u = rng.uniform(0.01, 0.25, 3).astype(dtype)
        factor = float(s * t / u)
        product = a.astype(np.int32) @ b.astype(np.int32)
        expected = np.clip(np.rint(product * factor), -128, 127).astype(np.int8)
        actual = native.run(a=a, b=b, s=s, t=t, u=u, z=np.int8(0))["y"]
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(
    defs.onnx_opset_version() < 25, reason="2-bit grids require opset 25"
)
@pytest.mark.parametrize(
    "grid", sorted(t for t in STORAGE_TYPES if element_bits(t) <= 8 and t != E8M0)
)
@pytest.mark.parametrize("scalar", [T.FLOAT16, T.BFLOAT16, T.FLOAT])
def test_affine_quantization_matches_reference_for_varied_scales(
    grid: int, scalar: int, tmp_path: Path
) -> None:
    from onnx.reference import ReferenceEvaluator

    rng = np.random.default_rng(763824)
    dtype = helper.tensor_dtype_to_np_dtype(scalar)
    grid_dtype = helper.tensor_dtype_to_np_dtype(grid)
    model = _affine_model(grid, scalar)
    reference = ReferenceEvaluator(model)
    native = compile_onnx(model, tmp_path).load()
    for i in range(8):
        s = rng.uniform(0.01, 2.1, 3).astype(dtype)
        if i < 2:
            s = np.array([2**-16, 2**-8, 2**9], dtype=dtype)
        z = np.zeros(3, dtype=grid_dtype)
        if grid in SUBBYTE_INTS:
            z = rng.integers(-2, 3, 3).astype(grid_dtype)
        if i % 2:
            x = (rng.integers(-5, 5, (4, 3)) + 0.5).astype(dtype) * s
        else:
            x = rng.uniform(-5, 5, (4, 3)).astype(dtype) * s
        feeds = {"x": x, "s": s, "z": z}
        expected = reference.run(None, feeds)
        assert isinstance(expected, list)
        outputs = native.run(feeds)
        for name, array in zip(("q", "y"), expected, strict=True):
            np.testing.assert_array_equal(
                outputs[name].view(np.uint8), array.view(np.uint8)
            )


@pytest.mark.parametrize("elem_type", sorted(HALF_TYPES))
def test_half_math_decodes_operands_inside_the_loop(
    elem_type: int, tmp_path: Path
) -> None:
    from onnx.reference import ReferenceEvaluator

    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    x = np.array(
        [0, -0.0, np.inf, -np.inf, np.nan, -2.5, 1.75, 2**-23], dtype=dtype
    ).reshape(8, 1)
    b = np.array([0, -0.0, np.inf, np.nan, 1.5, -0.75], dtype=dtype)
    unary = {"Abs", "Neg", "Relu", "IsInf", "IsNaN"}
    predicates = {
        "IsInf",
        "IsNaN",
        "Equal",
        "Less",
        "LessOrEqual",
        "Greater",
        "GreaterOrEqual",
    }
    nodes = []
    outputs = []
    for op in sorted(
        unary | predicates | {"Add", "Sub", "Mul", "Div", "Min", "Max", "Mod"}
    ):
        names = ["x"] if op in unary else ["x", "b"]
        if op == "Mod":
            nodes.append(helper.make_node(op, names, [op], fmod=1))
        else:
            nodes.append(helper.make_node(op, names, [op]))
        target = T.BOOL if op in predicates else elem_type
        shape = x.shape if op in unary else (x.size, b.size)
        outputs.append(helper.make_tensor_value_info(op, target, shape))
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "arith",
            [
                helper.make_tensor_value_info("x", elem_type, x.shape),
                helper.make_tensor_value_info("b", elem_type, b.shape),
            ],
            outputs,
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["arena_bytes"] == 0
    actual = result.load().run(x=x, b=b)
    with np.errstate(all="ignore"):
        expected = ReferenceEvaluator(model).run(None, {"x": x, "b": b})
    assert isinstance(expected, list)
    for output, array in zip(outputs, expected, strict=True):
        values = actual[output.name]
        assert values.dtype == array.dtype
        if values.dtype == np.bool_:
            np.testing.assert_array_equal(values, array)
        else:
            np.testing.assert_array_equal(np.isnan(values), np.isnan(array))
            valid = ~np.isnan(array)
            np.testing.assert_array_equal(
                values.view(np.uint16)[valid], array.view(np.uint16)[valid]
            )


@pytest.mark.parametrize("elem_type", sorted(HALF_TYPES))
def test_half_rounds_intermediate_results_before_the_next_node(
    elem_type: int, tmp_path: Path
) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    step = np.array([2.0 ** (-BINARY_FORMATS[elem_type].fraction - 1)], dtype=dtype)
    model = _model(
        [
            helper.make_node("Add", ["x", "step"], ["h"]),
            helper.make_node("Add", ["h", "step"], ["y"]),
        ],
        elem_type,
        {"y": elem_type},
        8,
    )
    model.graph.initializer.append(numpy_helper.from_array(step, "step"))
    x = np.ones(8, dtype=dtype)
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["arena_bytes"] == x.nbytes
    np.testing.assert_array_equal(result.load().run(x=x)["y"], x)


@pytest.mark.parametrize(
    "elem_type", sorted(t for t, fmt in BINARY_FORMATS.items() if fmt.bits == 8)
)
def test_float8_predicates_decode_special_values(
    elem_type: int, tmp_path: Path
) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    x = np.arange(256, dtype=np.uint8).view(dtype)
    model = _model(
        [
            helper.make_node("IsInf", ["x"], ["negative"], detect_positive=0),
            helper.make_node("IsNaN", ["x"], ["nan"]),
        ],
        elem_type,
        {"negative": T.BOOL, "nan": T.BOOL},
        x.size,
    )
    values = x.astype(np.float32)
    result = compile_onnx(model, tmp_path).load().run(x=x)
    np.testing.assert_array_equal(result["negative"], np.isneginf(values))
    np.testing.assert_array_equal(result["nan"], np.isnan(values))


@pytest.mark.skipif(T.BFLOAT16 not in HALF_TYPES, reason="bfloat16 unavailable")
@pytest.mark.parametrize("source", [T.INT32, T.UINT32, T.INT64, T.UINT64])
def test_wide_integer_to_bfloat16_rounds_only_once(source: int, tmp_path: Path) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(source)
    numbers: list[int] = []
    rounded: list[int] = []
    for exponent in range(24, element_bits(source) - int(dtype.kind == "i")):
        gap = 1 << (exponent - 7)
        for significand in (128, 129):
            lower = significand * gap
            midpoint = lower + gap // 2
            for sign in (-1, 1) if dtype.kind == "i" else (1,):
                numbers.extend([sign * (midpoint + diff) for diff in (-1, 0, 1)])
                rounded.extend(
                    [
                        sign * (lower + diff)
                        for diff in (0, (significand % 2) * gap, gap)
                    ]
                )
    x = np.array(numbers, dtype=dtype)
    model = _model(
        [helper.make_node("Cast", ["x"], ["y"], to=T.BFLOAT16)],
        source,
        {"y": T.BFLOAT16},
        x.size,
    )
    actual = compile_onnx(model, tmp_path).load().run(x=x)["y"]
    np.testing.assert_array_equal(
        actual.astype(np.float64), np.array(rounded, dtype=np.float64)
    )


@pytest.mark.parametrize("target", [T.INT8, T.UINT8, T.INT64, T.UINT64])
def test_reduced_float_to_integer_checks_range_after_truncation(
    target: int, tmp_path: Path
) -> None:
    from fnnx.extras.compilers.c.errors import HarnessError

    model = _model(
        [helper.make_node("Cast", ["x"], ["y"], to=target)],
        T.FLOAT16,
        {"y": target},
        3,
    )
    native = compile_onnx(model, tmp_path).load()
    dtype = helper.tensor_dtype_to_np_dtype(target)
    lower = -128.75 if dtype.kind == "i" else -0.75
    x = np.array([lower, 1.75, 127.5], dtype=np.float16)
    np.testing.assert_array_equal(native.run(x=x)["y"], x.astype(dtype))
    invalid = [np.nan, np.inf, -np.inf]
    if target in (T.INT8, T.UINT8):
        invalid += [256.0, -129.0]
    for bad in invalid:
        x[2] = bad
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=x)


@pytest.mark.parametrize("source", sorted(SUBBYTE_INTS))
def test_subbyte_integer_sign_extension_and_widening(
    source: int, tmp_path: Path
) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(source)
    raw = np.arange(1 << element_bits(source), dtype=np.uint8)
    inputs = raw.view(dtype)
    targets = (T.INT8, T.UINT8, T.INT16, T.UINT16, T.INT32, T.UINT32, T.INT64, T.UINT64)
    outputs: dict[str, int] = {f"out{t}": t for t in targets}
    model = _model(
        [helper.make_node("Cast", ["x"], [name], to=t) for name, t in outputs.items()],
        source,
        outputs,
        inputs.size,
    )
    actual = compile_onnx(model, tmp_path).load().run(x=inputs)
    signed = inputs.astype(np.int32)
    for name, target in outputs.items():
        expected = signed.astype(helper.tensor_dtype_to_np_dtype(target))
        np.testing.assert_array_equal(actual[name], expected)


@pytest.mark.skipif(T.BFLOAT16 not in HALF_TYPES, reason="bfloat16 unavailable")
@pytest.mark.parametrize("target", [T.INT64, T.UINT64])
def test_bfloat16_checks_integer_limit_before_cast(target: int, tmp_path: Path) -> None:
    from fnnx.extras.compilers.c.errors import HarnessError

    model = _model(
        [helper.make_node("Cast", ["x"], ["y"], to=target)],
        T.BFLOAT16,
        {"y": target},
        1,
    )
    native = compile_onnx(model, tmp_path).load()
    dtype = helper.tensor_dtype_to_np_dtype(T.BFLOAT16)
    high = 2 ** (63 if target == T.INT64 else 64)
    below = high - high // 256
    for value in (below, -high if target == T.INT64 else 0):
        result = native.run(x=np.array([float(value)], dtype=dtype))
        assert int(result["y"][0]) == value
    with pytest.raises(HarnessError, match="status 1"):
        native.run(x=np.array([float(high)], dtype=dtype))


_NATIVE_INTEGERS = (
    T.INT8,
    T.UINT8,
    T.INT16,
    T.UINT16,
    T.INT32,
    T.UINT32,
    T.INT64,
    T.UINT64,
)


@pytest.mark.parametrize("source", [T.FLOAT, T.DOUBLE])
@pytest.mark.parametrize("target", _NATIVE_INTEGERS)
def test_native_float_cast_checks_truncated_integer_range(
    source: int, target: int, tmp_path: Path
) -> None:
    from fnnx.extras.compilers.c.errors import HarnessError

    model = _model(
        [helper.make_node("Cast", ["x"], ["y"], to=target)],
        source,
        {"y": target},
        1,
    )
    src = helper.tensor_dtype_to_np_dtype(source)
    dst = helper.tensor_dtype_to_np_dtype(target)
    native = compile_onnx(model, tmp_path).load()
    lo = src.type(np.iinfo(dst).min)
    high = src.type(int(np.iinfo(dst).max) + 1)
    below = np.nextafter(high, src.type(0))
    invalid_low = min(src.type(lo - 1), np.nextafter(lo, src.type(-np.inf)))
    values = [lo, np.nextafter(lo, high), -0.999, -0.0, 0.999, 1.99, below]
    if dst.kind == "i":
        values.extend([-1.99, src.type(lo - 0.75)])
    for value in values:
        x = np.array([value], src)
        assert int(native.run(x=x)["y"][0]) == int(x[0])
    for invalid in [np.nan, np.inf, -np.inf, high, invalid_low]:
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=np.array([invalid], src))


@pytest.mark.parametrize("source", _NATIVE_INTEGERS)
def test_all_integer_endpoints_follow_twos_complement(
    source: int, tmp_path: Path
) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(source)
    limits = np.iinfo(dtype)
    values = {int(limits.min), int(limits.max)}
    for width in (2, 4, 8, 16, 32, 64):
        for power in (width - 1, width):
            values.update(
                sign * (1 << power) + d for sign in (-1, 1) for d in (-1, 0, 1)
            )
    inputs = sorted(v for v in values if limits.min <= v <= limits.max)
    outputs = {f"out{t}": t for t in (*_NATIVE_INTEGERS, *SUBBYTE_INTS)}
    model = _model(
        [helper.make_node("Cast", ["x"], [name], to=t) for name, t in outputs.items()],
        source,
        outputs,
        len(inputs),
    )
    actual = compile_onnx(model, tmp_path).load().run(x=np.array(inputs, dtype))
    for name, target in outputs.items():
        modulus = 1 << element_bits(target)
        if target in SUBBYTE_INTS:
            signed = SUBBYTE_INTS[target][1]
        else:
            signed = helper.tensor_dtype_to_np_dtype(target).kind == "i"
        offset = modulus // 2 if signed else 0
        expected = [(v + offset) % modulus - offset for v in inputs]
        assert [int(v) for v in actual[name]] == expected


@pytest.mark.parametrize("target", sorted(SUBBYTE_INTS))
def test_subbyte_truncation_checks_nonfinite_values(
    target: int, tmp_path: Path
) -> None:
    from fnnx.extras.compilers.c.errors import HarnessError

    model = _model(
        [helper.make_node("Cast", ["x"], ["y"], to=target)],
        T.DOUBLE,
        {"y": target},
        1,
    )
    native = compile_onnx(model, tmp_path).load()
    for value in (-257.75, -0.99, 0.99, 3.99, 15.75, 2.0**100):
        result = native.run(x=np.array([value], np.float64))
        assert result["y"].view(np.uint8)[0] == int(value) % (1 << element_bits(target))
    for invalid in (np.nan, np.inf, -np.inf):
        with pytest.raises(HarnessError, match="status 1"):
            native.run(x=np.array([invalid], np.float64))


@pytest.mark.parametrize(
    "grid", sorted(t for t, fmt in BINARY_FORMATS.items() if fmt.bits == 6)
)
@pytest.mark.parametrize("scalar", [T.FLOAT16, T.BFLOAT16, T.FLOAT])
def test_six_bit_grids_honor_fractional_offsets_and_signed_zero(
    grid: int, scalar: int, tmp_path: Path
) -> None:
    from onnx.reference import ReferenceEvaluator

    model = _affine_model(grid, scalar)
    dtype = helper.tensor_dtype_to_np_dtype(scalar)
    grid_dtype = helper.tensor_dtype_to_np_dtype(grid)
    rng = np.random.default_rng(413)
    oracle = ReferenceEvaluator(model)
    artifact = compile_onnx(model, tmp_path)
    assert artifact.report["entrypoint"]["outputs"][0]["bytes"] == 12
    native = artifact.load()
    for i in range(24):
        z = rng.integers(0, 64, 3, dtype=np.uint8).view(grid_dtype)
        s = rng.uniform(0.01, 2.1, 3).astype(dtype)
        x = rng.uniform(-5, 5, (4, 3)).astype(dtype) * s
        if not i:
            z[0] = 0
            x[0, 0] = -0.0
        feeds = {"x": x, "s": s, "z": z}
        if scalar == T.BFLOAT16:
            # Explicitly add at BF16 precision. Some ml_dtypes releases
            # otherwise promote BF16 + FP6 to float32 in the reference.
            q = (x / s + z.astype(dtype)).astype(grid_dtype)
            y = (q.astype(np.float32) - z.astype(np.float32)) * s.astype(np.float32)
            expected = [q, y.astype(dtype)]
        else:
            reference = oracle.run(None, feeds)
            assert isinstance(reference, list)
            expected = reference
        result = native.run(feeds)
        for name, value in zip(("q", "y"), expected, strict=True):
            np.testing.assert_array_equal(
                result[name].view(np.uint8), value.view(np.uint8)
            )
    model.opset_import[0].version = 27
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize(
    "grid", sorted(t for t, fmt in BINARY_FORMATS.items() if fmt.bits == 6)
)
def test_float6_quantization_without_zero_preserves_sign(
    grid: int, tmp_path: Path
) -> None:
    from onnx.reference import ReferenceEvaluator

    model = _affine_model(grid, T.FLOAT)
    del model.graph.input[-1]
    for node in model.graph.node:
        del node.input[-1]
    model.graph.node[0].attribute.append(helper.make_attribute("output_dtype", grid))
    feeds = {
        "x": np.array(
            [
                [-0.0, 0.0, -0.0625],
                [0.8125, -2.5, -100.5],
                [1.0, 2.0, 3.0],
                [0.99, -0.001, -0.0],
            ],
            np.float32,
        ),
        "s": np.array([1.0, 0.5, 2.0], np.float32),
    }
    expected = ReferenceEvaluator(model).run(None, feeds)
    result = compile_onnx(model, tmp_path).load().run(feeds)
    for name, value in zip(("q", "y"), expected, strict=True):
        np.testing.assert_array_equal(result[name].view(np.uint8), value.view(np.uint8))


@pytest.mark.parametrize("target", sorted(SUBBYTE_INTS))
@pytest.mark.parametrize("source", [T.FLOAT16, T.BFLOAT16, T.FLOAT, T.DOUBLE])
def test_constant_and_runtime_subbyte_casts_use_finite_modulo(
    tmp_path: Path, source: int, target: int
) -> None:
    from fnnx.extras.compilers.c.errors import HarnessError

    width = element_bits(target)
    dtype = helper.tensor_dtype_to_np_dtype(source)
    target_dtype = helper.tensor_dtype_to_np_dtype(target)
    rng = np.random.default_rng(1287)
    values = np.concatenate(
        (
            rng.uniform(-1e3, 1e3, 180),
            np.arange(-20, 21, 0.25),
            [-0.0, 2.0**14, -(2.0**14)],
        )
    ).astype(dtype)
    names = ("runtime", "fixed", "runtime_like", "fixed_like")
    model = _model(
        [
            helper.make_node("Cast", ["x"], ["runtime"], to=target),
            helper.make_node("Cast", ["w"], ["fixed"], to=target),
            helper.make_node("CastLike", ["x", "z"], ["runtime_like"]),
            helper.make_node("CastLike", ["w", "z"], ["fixed_like"]),
        ],
        source,
        dict.fromkeys(names, target),
        values.size,
    )
    model.opset_import[0].version = 25
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(values, "w"),
            numpy_helper.from_array(np.zeros(1, dtype=target_dtype), "z"),
        ]
    )
    expected = np.array([int(value) % (1 << width) for value in values], dtype=np.uint8)
    result = compile_onnx(model, tmp_path).load().run(x=values)
    for name in names:
        np.testing.assert_array_equal(result[name].view(np.uint8), expected)

    invalid = values.copy()
    invalid[1] = np.inf
    model.graph.initializer[0].CopyFrom(numpy_helper.from_array(invalid, "w"))
    with pytest.raises(HarnessError, match="status 1"):
        compile_onnx(model, tmp_path / "nonfinite").load().run(x=values)


@pytest.mark.parametrize(
    "elem_type", sorted(t for t in STORAGE_TYPES if element_bits(t) < 8)
)
@pytest.mark.parametrize("use_raw", [True, False])
def test_packed_initializers_and_unpacked_runtime_io(
    elem_type: int, use_raw: bool, tmp_path: Path
) -> None:
    bits = element_bits(elem_type)
    codes = [v & ((1 << bits) - 1) for v in [63, 1, 21, 15, 32, 0, 42]]
    size = len(codes)
    packed = sum(code << (bits * i) for i, code in enumerate(codes))
    payload = packed.to_bytes((bits * size + 7) // 8, "little")
    model = _model([], elem_type, {"w": elem_type, "x": elem_type}, size)
    weight = model.graph.initializer.add(name="w", data_type=elem_type, dims=[size])
    if use_raw:
        weight.raw_data = payload
    else:
        weight.int32_data.extend(codes if bits == 6 else list(payload))
    artifact = compile_onnx(model, tmp_path / "valid")
    assert artifact.report["memory"]["weights_bytes"] == size
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    x = np.array(codes[::-1], dtype=np.uint8).view(dtype)
    outputs = artifact.load().run(x=x)
    for name, expected in (("x", codes[::-1]), ("w", codes)):
        assert outputs[name].dtype == dtype
        np.testing.assert_array_equal(outputs[name].view(np.uint8), expected)

    if use_raw:
        weight.raw_data = payload[:-1]
    else:
        del weight.int32_data[-1]
    with pytest.raises(CompileError, match="Packed tensor `w`"):
        compile_onnx(model, tmp_path / "invalid")


@pytest.mark.parametrize(
    "grid", sorted(t for t, fmt in BINARY_FORMATS.items() if fmt.bits == 6)
)
def test_constant_bfloat16_quantization_rounds_before_float6_cast(
    grid: int, tmp_path: Path
) -> None:
    step = 2.0 ** -BINARY_FORMATS[grid].fraction
    dtype = helper.tensor_dtype_to_np_dtype(T.BFLOAT16)
    grid_dtype = helper.tensor_dtype_to_np_dtype(grid)
    model = _affine_model(grid, T.BFLOAT16)
    below_midpoint = np.nextafter(
        np.array(1.5 * step, dtype=dtype), np.array(0, dtype=dtype)
    )
    feeds = {
        "x": np.full((4, 3), below_midpoint, dtype=dtype),
        "s": np.ones(3, dtype=dtype),
        "z": np.ones(3, dtype=grid_dtype),
    }
    del model.graph.input[:]
    model.graph.initializer.extend(
        numpy_helper.from_array(value, name) for name, value in feeds.items()
    )
    outputs = compile_onnx(model, tmp_path).load().run({})
    np.testing.assert_array_equal(outputs["q"].astype(np.float32), 1.0 + 2.0 * step)
    np.testing.assert_array_equal(outputs["y"].astype(np.float32), 2.0 * step)
