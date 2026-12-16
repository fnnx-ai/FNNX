import random
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, NodeProto, TensorProto, helper
from test_extra_compiler_bundle import _Node, _manifest_tensor, _spec, _write_bundle
from test_extra_compiler_memory import _model
from test_extra_compiler_target_abi import _compiler

from fnnx.extras.compilers.c import compile_bundle, compile_onnx
from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.codegen import StaticBuffer, build_program
from fnnx.extras.compilers.c.onnx.frontend import prepare_model
from fnnx.extras.compilers.c.onnx.header import render_header
from fnnx.extras.compilers.c.onnx.loader import load_model
from fnnx.extras.compilers.c.onnx.memory import plan_memory


def _double(source: str, dest: str) -> list[NodeProto]:
    return [
        helper.make_node("Neg", [source], ["negative"]),
        helper.make_node("Concat", ["negative", source], ["wide"], axis=1),
        helper.make_node("Neg", ["wide"], ["flipped"]),
        helper.make_node(
            "Split", ["flipped"], ["left", "right"], axis=1, num_outputs=2
        ),
        helper.make_node("Sub", ["left", "right"], [dest]),
    ]


@pytest.mark.parametrize("runtime", [False, True])
def test_peak_includes_all_inputs_and_outputs_of_split(
    tmp_path: Path, runtime: bool
) -> None:
    model = _model(_double("x", "y"))
    result = (
        compile_onnx(model, tmp_path, runtime_dims={"batch": 7})
        if runtime
        else compile_onnx(model, tmp_path, dim_bindings={"batch": 7})
    )
    # The two narrow outputs can occupy separate halves of the dead wide input.
    assert result.report["memory"]["arena_bytes"] == 4 * 3 * 7 * 4
    assert result.report["memory_plan"]["planned_buffers"] == 1
    native = result.load()
    for batch in (7, 1, 3, 6, 2, 5, 4) if runtime else (7,):
        x = np.arange(batch * 3, dtype=np.float32).reshape(batch, 3) - 7
        np.testing.assert_array_equal(native.run(x=x)["y"], 2 * x)


def test_packed_pipeline_retains_live_ports_and_independent_calls(
    tmp_path: Path,
) -> None:
    model = _model(_double("x", "y"))
    spec = _spec(["batch", 3])
    nodes = [
        _Node(f"layer{i}", model, (f"v{i}",), (f"v{i + 1}",), (spec,), (spec,))
        for i in range(3)
    ]
    bundle = _write_bundle(
        tmp_path / "double.fnnx",
        nodes,
        [_manifest_tensor("v0")],
        [_manifest_tensor("v3")],
    )
    result = compile_bundle(bundle, tmp_path / "out", runtime_dims={"batch": 5})
    assert result.report["memory_plan"]["planned_buffers"] == 1
    native = result.load()
    for batch in (4, 1, 5, 3, 2):
        x = np.arange(batch * 3, dtype=np.float32).reshape(batch, 3) - 4
        np.testing.assert_array_equal(native.run(v0=x)["v3"], 8 * x)
        np.testing.assert_array_equal(native.run_node("layer1", {"x": x})["y"], 2 * x)


def _conditional_loop() -> ModelProto:
    tensor = helper.make_tensor_value_info
    dtype = TensorProto.FLOAT
    shape = [1, 3]
    active = tensor("active", TensorProto.BOOL, [])
    step = tensor("step", TensorProto.INT64, [])
    branch = helper.make_graph(
        _double("state", "twice"), "double", [], [tensor("twice", dtype, shape)]
    )
    other = helper.make_graph(
        [helper.make_node("Neg", ["state"], ["negative_state"])],
        "negate",
        [],
        [tensor("negative_state", dtype, shape)],
    )
    body = helper.make_graph(
        [
            helper.make_node("Identity", ["active"], ["more"]),
            helper.make_node(
                "If", ["choose"], ["update"], then_branch=branch, else_branch=other
            ),
            helper.make_node("Add", ["update", "base"], ["next"]),
        ],
        "step",
        [step, active, tensor("state", dtype, shape)],
        [tensor("more", TensorProto.BOOL, []), tensor("next", dtype, shape)],
    )
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Abs", ["x"], ["base"]),
                helper.make_node("Loop", ["count", "", "x"], ["y"], body=body),
            ],
            "conditional",
            [
                tensor("count", TensorProto.INT64, []),
                tensor("choose", TensorProto.BOOL, []),
                tensor("x", dtype, shape),
            ],
            [tensor("y", dtype, shape)],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


def test_captured_values_and_loop_states_live_across_branches(tmp_path: Path) -> None:
    result = compile_onnx(_conditional_loop(), tmp_path)
    assert "packed arena" in result.header_path.read_text()
    native = result.load()
    x = np.array([[-3, 1, 4]], dtype=np.float32)
    for count, choose in ((3, True), (2, False), (0, True), (5, False)):
        expected = x
        for _ in range(count):
            expected = (2 * expected if choose else -expected) + np.abs(x)
        np.testing.assert_array_equal(
            native.run(
                x=x, count=np.array(count, dtype=np.int64), choose=np.array(choose)
            )["y"],
            expected,
        )


def test_deterministic_typed_ranges_do_not_overlap_at_any_live_step() -> None:
    template = build_program(prepare_model(load_model(_model(_double("x", "y")))))
    rng = random.Random(632105)
    dtypes = [
        TensorProto.FLOAT,
        TensorProto.INT32,
        TensorProto.UINT8,
        TensorProto.STRING,
    ]
    private = StaticBuffer("workspace", "workspace", TensorProto.FLOAT, (19,), None)
    packed = 0
    for _ in range(100):
        buffers = tuple(
            StaticBuffer(
                f"b{i}", f"b{i}", rng.choice(dtypes), (rng.randrange(10),), None
            )
            for i in range(40)
        )
        intervals = [sorted((rng.randrange(20), rng.randrange(20))) for _ in buffers]
        uses = tuple(
            tuple(
                b.symbol
                for b, ends in zip(buffers, intervals, strict=True)
                if step in ends
            )
            for step in range(20)
        )
        program = replace(
            template,
            scratch=(*buffers, private),
            buffer_uses=uses,
            body=tuple(b.symbol for b in buffers),
        )
        planned = plan_memory(program)
        assert plan_memory(program) == planned
        assert private in planned.scratch
        storage = {b.symbol: b for b in planned.scratch}
        occupied: list[set[tuple[str, int]]] = [set() for _ in uses]
        for b, expr, (first, last) in zip(
            buffers, planned.body, intervals, strict=True
        ):
            match = re.fullmatch(r"(b\d+)|\((b\d+) \+ (\d+)u\)", expr)
            assert match
            root = storage[match[1] or match[2]]
            offset = int(match[3] or 0)
            packed += int(offset > 0)
            assert b.elem_type == root.elem_type
            assert offset + b.declared_count <= root.declared_count
            cells = {(root.symbol, k) for k in range(offset, offset + b.declared_count)}
            for step in range(first, last + 1):
                assert occupied[step].isdisjoint(cells)
                occupied[step].update(cells)
    assert packed > 0


def test_dense_overlaps_keep_independent_arrays() -> None:
    program = build_program(prepare_model(load_model(_model(_double("x", "y")))))
    scratch = tuple(
        StaticBuffer(f"t{i}", f"t{i}", TensorProto.FLOAT, (i,), None)
        for i in range(256)
    )
    dense = replace(
        program, scratch=scratch, buffer_uses=(tuple(b.symbol for b in scratch),)
    )
    assert plan_memory(dense) == dense


def test_packed_arena_byte_count_must_fit_the_target(tmp_path: Path) -> None:
    command = _compiler(True)
    model = _model(_double("x", "y"))
    for value in (model.graph.input[0], model.graph.output[0]):
        value.type.tensor_type.shape.dim[1].dim_value = 2**28
    artifact = compile_onnx(model, tmp_path)
    assert artifact.report["memory"]["arena_bytes"] == 2**32
    proc = subprocess.run([*command, str(artifact.header_path)], capture_output=True)
    assert proc.returncode != 0
    assert b"_arena_1_fits_size_t" in proc.stderr


def test_unrepresentable_arena_literal_is_rejected() -> None:
    program = build_program(prepare_model(load_model(_model(_double("x", "y")))))
    huge = replace(program.scratch[0], shape=(2**64,))
    with pytest.raises(CompileError, match="64-bit"):
        render_header(replace(program, scratch=(huge,)))


def test_empty_slice_neighbor_does_not_consume_or_write_a_range(tmp_path: Path) -> None:
    nodes = _double("x", "y")
    nodes[3:4] = [
        helper.make_node(
            "Split", ["flipped", "widths"], ["first", "empty", "right"], axis=1
        ),
        helper.make_node("Concat", ["first", "empty"], ["left"], axis=1),
    ]
    model = _model(nodes)
    model.graph.initializer.append(
        helper.make_tensor("widths", TensorProto.INT64, [3], [3, 0, 3])
    )
    result = compile_onnx(model, tmp_path, dim_bindings={"batch": 1})
    assert result.report["memory"]["arena_bytes"] == 4 * 3 * 4
    x = np.array([[-3, 1, 7]], dtype=np.float32)
    np.testing.assert_array_equal(result.load().run(x=x)["y"], 2 * x)
