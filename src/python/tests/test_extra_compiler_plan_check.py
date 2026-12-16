from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("onnx")

from onnx import TensorProto as T
from test_extra_compiler_bundle import _Node, _manifest_tensor, _spec, _write_bundle
from test_extra_compiler_packing import _conditional_loop, _double, _model
from test_extra_compiler_state_copies import _recurrence

from fnnx.extras.compilers.c import CompileError, compile_bundle
from fnnx.extras.compilers.c.onnx import api
from fnnx.extras.compilers.c.onnx.codegen import Program, StaticBuffer, build_program
from fnnx.extras.compilers.c.onnx.frontend import prepare_model
from fnnx.extras.compilers.c.onnx.loader import load_model
from fnnx.extras.compilers.c.onnx.memory import plan_memory
from fnnx.extras.compilers.c.onnx.plan_check import verify_plan


def _program() -> Program:
    return Program(
        prefix="test",
        graph_name="test",
        source="",
        opsets={},
        dim_bindings={},
        inputs=(),
        outputs=(),
        weights=(),
        scratch=tuple(StaticBuffer(s, s, T.FLOAT, (3,), None) for s in ("a", "b")),
        functions=(),
        body=(),
        buffer_uses=(("a",), ("a", "b"), ("b",)),
        inplace_pairs=(("a", "b"),),
    )


def test_whole_range_handoff_requires_a_terminal_read_and_kernel_permission() -> None:
    p = _program()
    valid = plan_memory(p)
    assert len(valid.scratch) == 1
    assert verify_plan(p, valid)["inplace_handoffs"] == 1
    a, b = p.scratch
    for invalid in (
        replace(p, inplace_pairs=()),
        replace(p, buffer_uses=(*p.buffer_uses, ("a",))),
        replace(p, scratch=(a, replace(b, shape=(1, 3)))),
        replace(p, scratch=(replace(a, call_local=True), b)),
    ):
        with pytest.raises(CompileError, match="overlap"):
            verify_plan(invalid, valid)
    shifted = replace(
        valid, scratch=(replace(a, shape=(4,)),), storage_aliases=(("b", "(a + 1u)"),)
    )
    with pytest.raises(CompileError, match="overlap"):
        verify_plan(p, shifted)


@pytest.mark.parametrize(
    "expr",
    ["c", "b", "(a + 4u)", "(a - 1u)", "(a + step)", "(a + 0.1u)", "(a + 3u) + 1"],
)
def test_bad_root_offset_or_expression(expr: str) -> None:
    p = _program()
    q = replace(plan_memory(p), storage_aliases=(("b", expr),))
    with pytest.raises(CompileError, match="placement"):
        verify_plan(p, q)


def test_missing_duplicate_mistyped_or_shrunken_storage() -> None:
    p = _program()
    q = plan_memory(p)
    (a,) = q.scratch
    for invalid in (
        replace(q, scratch=()),
        replace(q, scratch=(a, a)),
        replace(q, storage_aliases=q.storage_aliases * 2),
        replace(q, scratch=(replace(a, elem_type=T.INT32),)),
        replace(q, scratch=(replace(a, shape=(2,)),)),
        replace(q, scratch=(replace(a, shape=(-1, -3)),)),
    ):
        with pytest.raises(CompileError, match="workspace|Workspace"):
            verify_plan(p, invalid)
    with pytest.raises(CompileError, match="placement"):
        verify_plan(replace(p, buffer_uses=()), q)


def test_lower_bound_credits_possible_handoffs_but_never_mixes_types() -> None:
    p = _program()
    c = StaticBuffer("c", "c", T.INT64, (2,), None)
    private = StaticBuffer("private", "private", T.UINT8, (0,), None)
    p = replace(
        p, scratch=(*p.scratch, c, private), buffer_uses=(*p.buffer_uses, ("c",))
    )
    stats = verify_plan(p, p)
    assert stats["inplace_handoffs"] == 0
    assert stats["typed_payload_lower_bound_bytes"] == 12 + 16 + 1
    assert stats["above_lower_bound_bytes"] == 12
    assert stats["lower_bound_to_payload_ratio"] == 29 / 41
    assert stats["dedicated_buffers"] == 1
    empty = replace(p, scratch=(), buffer_uses=(), inplace_pairs=())
    assert verify_plan(empty, empty)["lower_bound_to_payload_ratio"] is None


def test_rewrite_disagreement_aborts_before_output(tmp_path: Path) -> None:
    p = build_program(prepare_model(load_model(_model(_double("x", "y")))))
    q = plan_memory(p)
    assert q.storage_aliases
    broken = replace(q, body=p.body)
    with (
        patch.object(api, "plan_memory", return_value=broken),
        pytest.raises(CompileError, match="references"),
    ):
        api.write_artifact(p, tmp_path / "out", options={})
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("op", ["Scan", "Loop"])
def test_captures_states_and_back_edges_must_stay_pinned(op: str) -> None:
    model = (
        _conditional_loop()
        if op == "Loop"
        else _recurrence("Scan", length=5, copy="Identity")
    )
    p = build_program(prepare_model(load_model(model)))
    q = plan_memory(p)
    assert verify_plan(p, q)["pinned_ranges"] == 1
    (pin,) = p.pins
    for key in ("next_state", "base" if op == "Loop" else "private"):
        symbol = next(b.symbol for b in p.scratch if b.name == key)
        for endpoint in (pin.begin, pin.end):
            uses = list(p.buffer_uses)
            uses[endpoint] = tuple(v for v in uses[endpoint] if v != symbol)
            with pytest.raises(CompileError, match="pin"):
                verify_plan(replace(p, buffer_uses=tuple(uses)), q)


def test_runtime_capacity_pipeline_pins_and_node_rewrites(tmp_path: Path) -> None:
    model = _model(_double("x", "y"))
    spec = _spec(["batch", 3])
    nodes = [
        _Node(f"stage{i}", model, (f"v{i}",), (f"v{i + 1}",), (spec,), (spec,))
        for i in range(3)
    ]
    bundle = _write_bundle(
        tmp_path / "pipeline.fnnx",
        nodes,
        [_manifest_tensor("v0")],
        [_manifest_tensor("v3")],
    )
    with patch.object(api, "plan_memory", wraps=plan_memory) as planner:
        result = compile_bundle(bundle, tmp_path / "header", runtime_dims={"batch": 9})
    p = planner.call_args.args[0]
    q = plan_memory(p)
    report = result.report["memory_verification"]
    assert report == verify_plan(p, q)
    assert report["pinned_ranges"] == 3
    assert report["typed_payload_lower_bound_bytes"] == 6 * 3 * 9 * 4
    first, *rest = q.nodes
    broken = replace(q, nodes=(replace(first, body=p.nodes[0].body), *rest))
    with pytest.raises(CompileError, match="references"):
        verify_plan(p, broken)
    uses = list(p.buffer_uses)
    uses[p.pins[1].end] = ()
    with pytest.raises(CompileError, match="pin"):
        verify_plan(replace(p, buffer_uses=tuple(uses)), q)
    (arena,) = q.scratch
    with pytest.raises(CompileError, match="placement"):
        verify_plan(
            p, replace(q, scratch=(replace(arena, shape=(arena.declared_count - 1,)),))
        )


def test_range_sweep_agrees_with_cell_oracle() -> None:
    rng = random.Random(631)
    template = _program()
    outcomes = set()
    for _ in range(150):
        buffers = tuple(
            StaticBuffer(f"b{i}", f"b{i}", T.FLOAT, (rng.randrange(4),), None)
            for i in range(9)
        )
        spans = [sorted((rng.randrange(8), rng.randrange(8))) for _ in buffers]
        uses = tuple(
            tuple(b.symbol for b, span in zip(buffers, spans) if t in span)
            for t in range(8)
        )
        offsets = [0] + [rng.randrange(96) for _ in buffers[1:]]
        occupied: set[tuple[int, int]] = set()
        clash = False
        aliases = []
        for i, (b, (first, last), offset) in enumerate(zip(buffers, spans, offsets)):
            if i:
                aliases.append((b.symbol, f"(b0 + {offset}u)" if offset else "b0"))
            for t in range(first, last + 1):
                for k in range(offset, offset + b.declared_count):
                    clash |= (t, k) in occupied
                    occupied.add((t, k))
        p = replace(template, scratch=buffers, buffer_uses=uses, inplace_pairs=())
        q = replace(
            p,
            scratch=(replace(buffers[0], shape=(100,)),),
            storage_aliases=tuple(aliases),
        )
        outcomes.add(clash)
        if clash:
            with pytest.raises(CompileError, match="overlap"):
                verify_plan(p, q)
        else:
            verify_plan(p, q)
    assert outcomes == {True, False}
