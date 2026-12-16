from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, NodeProto, TensorProto, helper
from test_extra_compiler_bundle import _Node, _manifest_tensor, _spec, _write_bundle

from fnnx.extras.compilers.c import compile_bundle, compile_onnx
from fnnx.extras.compilers.c.onnx.codegen import Program, build_program
from fnnx.extras.compilers.c.onnx.frontend import prepare_model
from fnnx.extras.compilers.c.onnx.loader import load_model
from fnnx.extras.compilers.c.onnx.memory import plan_memory
from fnnx.extras.compilers.c.onnx.runtime_dims import RuntimeDim
from fnnx.extras.compilers.c.onnx.specialize import specialize


def _model(nodes: list[NodeProto], width: int = 3) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            nodes,
            "reuse",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 3])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", width])],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


def test_reuse_respects_last_consumer_at_every_batch_size(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("Neg", ["x"], ["t"]),
            helper.make_node("Abs", ["t"], ["t_2"]),
            helper.make_node("Neg", ["t_2"], ["t_20"]),
            helper.make_node("Neg", ["t_20"], ["next"]),
            helper.make_node("Sub", ["t", "next"], ["y"]),
        ]
    )
    result = compile_onnx(model, tmp_path, runtime_dims={"batch": 7})
    assert result.report["memory"]["arena_bytes"] == 3 * 7 * 3 * 4
    native = result.load()
    for batch in (7, 1, 3, 5, 6, 2, 4):
        x = np.arange(batch * 3, dtype=np.float32).reshape(batch, 3) - 5
        np.testing.assert_array_equal(native.run({"x": x})["y"], -x - np.abs(x))


def test_slot_grows_to_fit_larger_tensor(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("Neg", ["x"], ["a"]),
            helper.make_node("Abs", ["a"], ["b"]),
            helper.make_node("Concat", ["b", "b"], ["wide"], axis=1),
            helper.make_node("Neg", ["wide"], ["y"]),
        ],
        width=6,
    )
    result = compile_onnx(model, tmp_path, dim_bindings={"batch": 2})
    assert result.report["memory"]["arena_bytes"] == (6 + 12) * 4
    assert result.report["memory_plan"] == {
        "original_arena_bytes": 24 * 4,
        "saved_bytes": 6 * 4,
        "original_buffers": 3,
        "planned_buffers": 2,
    }
    x = np.arange(6, dtype=np.float32).reshape(2, 3) - 3
    expected = -np.abs(np.concatenate([x, x], axis=1))
    np.testing.assert_array_equal(result.load().run({"x": x})["y"], expected)


def test_equal_byte_counts_keep_distinct_element_types(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("Neg", ["x"], ["a"]),
            helper.make_node("Cast", ["a"], ["b"], to=TensorProto.INT32),
            helper.make_node("Neg", ["b"], ["c"]),
            helper.make_node("Cast", ["c"], ["d"], to=TensorProto.FLOAT),
            helper.make_node("Abs", ["d"], ["y"]),
        ]
    )
    result = compile_onnx(model, tmp_path, dim_bindings={"batch": 1})
    assert result.report["memory"]["arena_bytes"] == 3 * 3 * 4
    x = np.array([[-3.4, 2.8, 0.125]], dtype=np.float32)
    np.testing.assert_array_equal(result.load().run({"x": x})["y"], np.abs(np.trunc(x)))


def test_pipeline_keeps_edges_live_during_calls(tmp_path: Path) -> None:
    model = _model(
        [
            helper.make_node("Neg", ["x"], ["a"]),
            helper.make_node("Sigmoid", ["a"], ["y"]),
        ]
    )
    spec = _spec(["batch", 3])
    nodes = [
        _Node(f"layer{i}", model, (f"v{i}",), (f"v{i + 1}",), (spec,), (spec,))
        for i in range(5)
    ]
    bundle = _write_bundle(
        tmp_path / "chain.fnnx",
        nodes,
        [_manifest_tensor("v0")],
        [_manifest_tensor("v5")],
    )
    result = compile_bundle(bundle, tmp_path / "out", runtime_dims={"batch": 4})
    assert result.report["memory_plan"]["original_buffers"] == 9
    assert result.report["memory"]["arena_bytes"] == 3 * 4 * 3 * 4
    native = result.load()
    for batch in (1, 4, 2, 3):
        x = np.arange(batch * 3, dtype=np.float32).reshape(batch, 3)
        expected: np.typing.NDArray[np.float32] = x
        for _ in nodes:
            expected = (1 / (1 + np.exp(expected))).astype(np.float32)
        np.testing.assert_allclose(native.run({"v0": x})["v5"], expected, atol=1e-6)
        np.testing.assert_allclose(
            native.run_node("layer2", {"x": x})["y"], 1 / (1 + np.exp(x)), atol=1e-6
        )


def test_different_schedule_at_one_size_disables_reuse() -> None:
    model = _model(
        [
            helper.make_node("Neg", ["x"], ["a"]),
            helper.make_node("Abs", ["a"], ["b"]),
            helper.make_node("Neg", ["b"], ["c"]),
            helper.make_node("Abs", ["c"], ["y"]),
        ]
    )
    dims = (RuntimeDim("batch", 8, "batch"),)

    def build(binding: Mapping[str, int]) -> Program:
        program = build_program(
            prepare_model(load_model(model), dim_bindings=binding), runtime_dims=dims
        )
        if binding["batch"] == 5:
            # Simulate a lowering that needs all three temporaries at once.
            return replace(
                program, buffer_uses=(tuple(b.symbol for b in program.scratch),)
            )
        return program

    assert len(plan_memory(build({"batch": 8})).scratch) == 2
    verified = specialize(build, dims, dim_bindings={})
    assert len(plan_memory(verified).scratch) == 3


def test_geometry_arrays_live_only_during_one_kernel(tmp_path: Path) -> None:
    layer_names = ["x", "a", "b", "c", "d", "e", "y"]
    nodes = [
        helper.make_node(
            "AveragePool", [source], [target], kernel_shape=[3], pads=[1, 1]
        )
        for source, target in zip(layer_names, layer_names[1:])
    ]
    signature: list[int | str] = ["batch", 2, 6]
    model = helper.make_model(
        helper.make_graph(
            nodes,
            "geometry",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, signature)],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, signature)],
        ),
        opset_imports=[helper.make_opsetid("", 22)],
    )
    body = build_program(prepare_model(load_model(model))).body
    calls = [i for i, statement in enumerate(body) if "(const size_t[])" in statement]
    assert len(calls) == len(nodes)
    for i in calls:
        assert body[i - 1] == "{"
        assert body[i + 1] == "}"

    result = compile_onnx(model, tmp_path, runtime_dims={"batch": 5})
    assert result.report["memory"]["arena_bytes"] == 2 * 5 * 2 * 6 * 4
    compiled = result.load()
    for batch in (1, 5, 3):
        data = np.arange(batch * 12, dtype=np.float32).reshape(batch, 2, 6)
        expected = data.copy()
        for _ in nodes:
            source = expected.copy()
            expected[..., 0] = source[..., :2].mean(axis=-1)
            expected[..., -1] = source[..., -2:].mean(axis=-1)
            expected[..., 1:-1] = (
                source[..., :-2] + source[..., 1:-1] + source[..., 2:]
            ) / 3
        np.testing.assert_array_equal(compiled.run(x=data)["y"], expected)
