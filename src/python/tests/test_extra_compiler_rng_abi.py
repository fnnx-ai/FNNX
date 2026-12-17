from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("onnx")

import numpy as np
from onnx import GraphProto, ModelProto, TensorProto as T, helper
from test_extra_compiler_workspace_c import _build, _COMPILERS

from fnnx.extras.compilers.c import compile_bundle, compile_onnx
from fnnx.extras.compilers.c.errors import HarnessError

pytestmark = pytest.mark.skipif(not _COMPILERS, reason="requires a C compiler")
_tensor = helper.make_tensor_value_info


def _unary(op: str, length: str | int = 2) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [helper.make_node(op, ["rng"], ["y"])],
            "stage",
            [_tensor("rng", T.FLOAT, [length])],
            [_tensor("y", T.FLOAT, [length])],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )


def test_callback_lifetime_and_input_name(tmp_path: Path) -> None:
    data = np.array([0.75, 0.25], np.float32)
    ordinary = compile_onnx(_unary("Identity"), tmp_path, prefix="regular")
    assert "fnnx_rng" not in ordinary.header_path.read_text()
    np.testing.assert_array_equal(ordinary.load().run(rng=data)["y"], data)
    model = compile_onnx(_unary("Bernoulli"), tmp_path).load()
    inputs = {"rng": data}
    with pytest.raises(HarnessError, match="rng"):
        model.run(inputs)

    def broken(seed: float | None, index: int) -> float:
        raise ValueError("draw failed")

    with pytest.raises(ValueError, match="draw failed"):
        model.run(inputs, rng=broken)
    np.testing.assert_array_equal(model.run(inputs, rng=lambda s, i: 0.5)["y"], [1, 0])


def test_rng_pipeline_and_node_entrypoints(tmp_path: Path) -> None:
    from test_extra_compiler_bundle import _Node, _manifest_tensor, _spec, _write_bundle

    spec = (_spec([2]),)
    nodes = [
        _Node("sample", _unary("Bernoulli"), ("x",), ("draw",), spec, spec),
        _Node("negate", _unary("Neg"), ("draw",), ("y",), spec, spec),
    ]
    bundle = _write_bundle(
        tmp_path / "model",
        nodes,
        [_manifest_tensor("x", [2])],
        [_manifest_tensor("y", [2])],
    )
    artifact = compile_bundle(bundle, tmp_path, prefix="pipeline")
    assert artifact.report["entrypoint"]["requires_rng"]
    assert [node.get("requires_rng", False) for node in artifact.report["nodes"]] == [
        True,
        False,
    ]
    loaded = artifact.load()
    data = np.array([0.5, 0.5], np.float32)
    draws = iter([0.4, 0.6, 0.8, 0.2])

    def uniform(seed: float | None, index: int) -> float:
        return next(draws)

    np.testing.assert_array_equal(loaded.run(x=data, rng=uniform)["y"], [-1, 0])
    np.testing.assert_array_equal(
        loaded.run_node("sample", {"rng": data}, rng=uniform)["y"], [0, 1]
    )
    np.testing.assert_array_equal(loaded.run_node("negate", rng=data)["y"], -data)


@pytest.mark.parametrize("compiler", _COMPILERS)
def test_caller_owned_streams(tmp_path: Path, compiler: str) -> None:
    graph = helper.make_graph(
        [helper.make_node("RandomUniform", [], ["y"], shape=[2], seed=2.5)],
        "draw",
        [],
        [_tensor("y", T.FLOAT, [2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    compile_onnx(model, tmp_path)
    compile_onnx(_unary("Bernoulli"), tmp_path, prefix="sample")
    _build(
        compiler,
        tmp_path,
        ("draw", "sample"),
        """
#include "draw.h"
#include "sample.h"
#include <assert.h>

static double uniform(void* state, const float* seed, size_t index) {
    unsigned* next = (unsigned*)state;
    assert(seed && *seed == 2.5f && index == *next % 2);
    return (*next)++ / 8.0;
}

int main(void) {
    draw_workspace_t workspace;
    unsigned first = 0, second = 0;
    fnnx_rng a = {&first, uniform}, b = {&second, uniform}, bad = {NULL, NULL};
    float out[2] = {-1, -1};
    assert(draw_run(out, NULL, &workspace) == DRAW_ERROR_INVALID_ARGUMENT);
    assert(draw_run(out, &bad, &workspace) == DRAW_ERROR_INVALID_ARGUMENT);
    assert(out[0] == -1 && out[1] == -1);
    assert(draw_run(out, &a, &workspace) == DRAW_OK);
    assert(draw_run(out, &a, &workspace) == DRAW_OK);
    assert(out[0] == 0.25f && out[1] == 0.375f);
    assert(draw_run(out, &b, &workspace) == DRAW_OK);
    assert(out[0] == 0.0f && out[1] == 0.125f);
    assert(first == 4 && second == 2);
    return 0;
}
""",
    )


def test_branch_only_samples_when_selected(tmp_path: Path) -> None:
    def branch(op: str) -> GraphProto:
        return helper.make_graph(
            [helper.make_node(op, ["x"], ["z"])], op, [], [_tensor("z", T.FLOAT, [2])]
        )

    graph = helper.make_graph(
        [
            helper.make_node(
                "If",
                ["active"],
                ["y"],
                then_branch=branch("RandomUniformLike"),
                else_branch=branch("Identity"),
            )
        ],
        "choose",
        [_tensor("active", T.BOOL, []), _tensor("x", T.FLOAT, [2])],
        [_tensor("y", T.FLOAT, [2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    loaded = compile_onnx(model, tmp_path).load()
    data = np.ones(2, np.float32)
    calls: list[int] = []

    def draw(seed: float | None, index: int) -> float:
        calls.append(index)
        return 0.5

    for enabled in (False, True):
        got = loaded.run(active=np.asarray(enabled), x=data, rng=draw)
        np.testing.assert_array_equal(got["y"], data * (0.5 if enabled else 1))
        assert calls == ([0, 1] if enabled else [])


def test_batch_consumes_only_active_draws(tmp_path: Path) -> None:
    loaded = compile_onnx(
        _unary("RandomUniformLike", "n"), tmp_path, runtime_dims={"n": 8}
    ).load()
    for size in (1, 3, 8):
        draws = iter(range(size))
        result = loaded.run(
            {"rng": np.zeros(size, np.float32)}, rng=lambda s, i: next(draws) / 8
        )
        np.testing.assert_array_equal(result["y"], np.arange(size) / 8)
        assert next(draws, None) is None


@pytest.mark.parametrize("op", ["Loop", "Scan"])
def test_repeated_body_uses_the_callers_stream(tmp_path: Path, op: str) -> None:
    draw = helper.make_node("RandomUniform", [], ["sample"], shape=[2])
    if op == "Loop":
        body = helper.make_graph(
            [helper.make_node("Identity", ["cond"], ["again"]), draw],
            "body",
            [_tensor("i", T.INT64, []), _tensor("cond", T.BOOL, [])],
            [_tensor("again", T.BOOL, []), _tensor("sample", T.FLOAT, [2])],
        )
        node = helper.make_node("Loop", ["n", "yes"], ["y"], body=body)
        inputs = []
        constants = [
            helper.make_tensor("n", T.INT64, [], [3]),
            helper.make_tensor("yes", T.BOOL, [], [True]),
        ]
        feeds = {}
    else:
        body = helper.make_graph(
            [draw],
            "body",
            [_tensor("step", T.FLOAT, [2])],
            [_tensor("sample", T.FLOAT, [2])],
        )
        node = helper.make_node("Scan", ["x"], ["y"], body=body, num_scan_inputs=1)
        inputs = [_tensor("x", T.FLOAT, [3, 2])]
        constants = []
        feeds = {"x": np.zeros((3, 2), np.float32)}
    graph = helper.make_graph(
        [node], "stream", inputs, [_tensor("y", T.FLOAT, [3, 2])], initializer=constants
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    loaded = compile_onnx(model, tmp_path).load()
    calls: list[int] = []

    def next_draw(seed: float | None, index: int) -> float:
        calls.append(index)
        return len(calls) / 8

    result = loaded.run(feeds, rng=next_draw)["y"]
    assert calls == [0, 1] * 3
    np.testing.assert_array_equal(result, np.arange(1, 7).reshape(3, 2) / 8)
