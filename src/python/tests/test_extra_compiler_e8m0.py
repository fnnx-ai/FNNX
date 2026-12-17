import shutil
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import TensorProto as T, helper, numpy_helper

from fnnx.extras.compilers.c import CompileError, compile_onnx, harness
from fnnx.extras.compilers.c.onnx.dtypes import E8M0, STORAGE_TYPES

pytestmark = pytest.mark.skipif(
    E8M0 not in STORAGE_TYPES
    or not any(shutil.which(name) for name in harness.COMPILER_CANDIDATES),
    reason="requires ONNX E8M0 and a C compiler",
)


@pytest.mark.parametrize("saturate", [False, True])
def test_e8m0_all_exponent_transitions_and_edges(
    saturate: bool, tmp_path: Path
) -> None:
    lower = np.exp2(np.arange(-127, 127, dtype=np.float64))
    middle = lower * 1.5
    finite = np.stack(
        [
            lower,
            np.nextafter(lower, np.inf),
            np.nextafter(middle, 0),
            middle,
            np.nextafter(middle, np.inf),
        ]
    )
    upper_bound = 2.0**127
    edges = [
        0.0,
        2.0**-128,
        upper_bound,
        np.nextafter(upper_bound, np.inf),
        np.inf,
        np.nan,
    ]
    x = np.concatenate((finite.ravel(), edges))
    modes = {"up": 1, "nearest": 3, "down": 5}
    graph = helper.make_graph(
        [
            helper.make_node(
                "Cast",
                ["x"],
                [mode],
                to=T.FLOAT8E8M0,
                saturate=int(saturate),
                round_mode=mode,
            )
            for mode in modes
        ],
        "exponents",
        [helper.make_tensor_value_info("x", T.DOUBLE, x.shape)],
        [helper.make_tensor_value_info(mode, T.FLOAT8E8M0, x.shape) for mode in modes],
    )
    outputs = compile_onnx(helper.make_model(graph), tmp_path).load().run(x=x)
    for mode, threshold in modes.items():
        finite_bits = np.arange(lower.size) + (
            np.arange(finite.shape[0])[:, None] >= threshold
        )
        edge_bits = (
            [0, 0, 254, 254, 254, 255] if saturate else [255, 255, 254, 255, 255, 255]
        )
        expected = np.concatenate((finite_bits.ravel(), edge_bits))
        np.testing.assert_array_equal(outputs[mode].view(np.uint8), expected)


@pytest.mark.parametrize("op", ["Cast", "CastLike"])
def test_e8m0_constant_and_runtime_cast_agree(op: str, tmp_path: Path) -> None:
    x = np.array([0.0, 2.0**-127, 0.65, 1.001, np.inf, np.nan], dtype=np.float32)
    weights = [numpy_helper.from_array(x, "w")]
    if op == "CastLike":
        dtype = helper.tensor_dtype_to_np_dtype(T.FLOAT8E8M0)
        weights.append(numpy_helper.from_array(np.ones(1, dtype=dtype), "like"))
    nodes = []
    for src, dst in (("x", "runtime"), ("w", "fixed")):
        if op == "CastLike":
            node = helper.make_node(op, [src, "like"], [dst], round_mode="down")
        else:
            node = helper.make_node(
                op, [src], [dst], round_mode="down", to=T.FLOAT8E8M0
            )
        nodes.append(node)
    graph = helper.make_graph(
        nodes,
        "constants",
        [helper.make_tensor_value_info("x", T.FLOAT, x.shape)],
        [
            helper.make_tensor_value_info(name, T.FLOAT8E8M0, x.shape)
            for name in ("runtime", "fixed")
        ],
        initializer=weights,
    )
    outputs = compile_onnx(helper.make_model(graph), tmp_path).load().run(x=x)
    for value in outputs.values():
        np.testing.assert_array_equal(value.view(np.uint8), [0, 0, 126, 127, 254, 255])


def test_e8m0_rejects_unknown_rounding_mode(tmp_path: Path) -> None:
    graph = helper.make_graph(
        [helper.make_node("Cast", ["x"], ["y"], to=T.FLOAT8E8M0, round_mode="towards")],
        "rounding",
        [helper.make_tensor_value_info("x", T.FLOAT, [1])],
        [helper.make_tensor_value_info("y", T.FLOAT8E8M0, [1])],
    )
    with pytest.raises(CompileError, match="round_mode"):
        compile_onnx(helper.make_model(graph), tmp_path)


def test_e8m0_per_channel_quantization_scales(tmp_path: Path) -> None:
    graph = helper.make_graph(
        [
            helper.make_node("QuantizeLinear", ["x", "s", "z"], ["q"], axis=1),
            helper.make_node(
                "DequantizeLinear", ["q", "s", "z"], ["y"], axis=1, output_dtype=T.FLOAT
            ),
        ],
        "microscale",
        [
            helper.make_tensor_value_info("x", T.FLOAT, [32, 4]),
            helper.make_tensor_value_info("s", T.FLOAT8E8M0, [4]),
            helper.make_tensor_value_info("z", T.INT8, [4]),
        ],
        [
            helper.make_tensor_value_info("q", T.INT8, [32, 4]),
            helper.make_tensor_value_info("y", T.FLOAT, [32, 4]),
        ],
    )
    model = helper.make_model(graph)
    native = compile_onnx(model, tmp_path).load()
    rng = np.random.default_rng(413)
    for _ in range(8):
        feeds = {
            "x": rng.normal(size=(32, 4)).astype(np.float32),
            "s": rng.integers(118, 130, 4, dtype=np.uint8).view(
                helper.tensor_dtype_to_np_dtype(T.FLOAT8E8M0)
            ),
            "z": rng.integers(-12, 12, 4, dtype=np.int8),
        }
        # ONNX 1.22's DequantizeLinear evaluator lacks output_dtype.
        scales = feeds["s"].astype(np.float32)
        zero = feeds["z"].astype(np.float32)
        q = np.clip(np.rint(feeds["x"] / scales) + zero, -128, 127).astype(np.int8)
        y = (q.astype(np.float32) - zero) * scales
        actual = native.run(feeds)
        np.testing.assert_array_equal(actual["q"], q)
        np.testing.assert_array_equal(actual["y"], y)
