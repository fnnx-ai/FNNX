from collections.abc import Callable, Mapping
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, helper
from test_extra_compiler_native_scan import _coupled
from test_extra_compiler_recurrences import (
    _lstm,
    _lstm_inputs,
    _ssm,
    _ssm_inputs,
    _unroll_lstm,
)
from test_extra_compiler_strings import _run_c
from test_extra_compiler_target_abi import _compiler

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.onnx import api
from fnnx.extras.compilers.c.onnx.loader import load_model
from fnnx.extras.compilers.c.onnx.runtime_dims import resolve_runtime_dims
from fnnx.extras.compilers.c.onnx.scan_time import direct_scan
from fnnx.extras.compilers.c.onnx.specialize import specialize


def _compare(
    model: ModelProto,
    feeds: Callable[[int], Mapping[str, object]],
    path: Path,
    maximum: int,
) -> None:
    with patch.object(
        api, "specialize", side_effect=AssertionError("expected direct Scan")
    ):
        quick = compile_onnx(model, path / "direct", runtime_dims={"steps": maximum})
    with patch.object(api, "direct_scan", return_value=None):
        checked = compile_onnx(model, path / "checked", runtime_dims={"steps": maximum})
    assert quick.report == checked.report
    first, second = quick.load(), checked.load()
    for steps in range(1, maximum + 1):
        inputs = feeds(steps)
        actual, expected = first.run(inputs), second.run(inputs)
        assert actual.keys() == expected.keys()
        for name in actual:
            np.testing.assert_array_equal(actual[name], expected[name])


@pytest.mark.parametrize("full", [False, True])
def test_direct_time_matches_exhaustive_for_each_packed_stride(
    tmp_path: Path, full: bool
) -> None:
    _compare(_ssm("steps", full), _ssm_inputs, tmp_path / "ssm", 4)
    _compare(_lstm("steps", full), _lstm_inputs, tmp_path / "lstm", 5)


def test_scan_large_capacity_uses_fixed_frames(tmp_path: Path) -> None:
    model = _lstm("steps", True)
    with patch.object(
        api, "specialize", side_effect=AssertionError("expected direct Scan")
    ):
        short = compile_onnx(model, tmp_path / "short", runtime_dims={"steps": 17})
        long = compile_onnx(model, tmp_path / "long", runtime_dims={"steps": 10000})
    assert short.report["memory"] == long.report["memory"]
    assert long.header_path.stat().st_size < 2 * short.header_path.stat().st_size
    inputs = _lstm_inputs(10000)
    actual = long.load().run(inputs)
    for name, value in _unroll_lstm(**inputs).items():
        np.testing.assert_allclose(actual[name], value, rtol=1e-5, atol=1e-6)


def test_empty_frames_and_invalid_lengths(tmp_path: Path) -> None:
    with patch.object(
        api, "specialize", side_effect=AssertionError("expected direct Scan")
    ):
        empty = compile_onnx(
            _coupled("time", 0), tmp_path / "empty", runtime_dims={"time": 8}
        )
        compile_onnx(_coupled("time", 3), tmp_path, runtime_dims={"time": 8})
    native = empty.load()
    for steps in range(1, 9):
        x = np.empty((steps, 0), dtype=np.float32)
        assert native.run(s=x[0], t=x[0], x=x)["ys"].shape == (steps, 0)
    source = tmp_path / "bounds.c"
    source.write_text(
        """
#include <assert.h>
#define COUPLED_IMPLEMENTATION
#include "coupled.h"
int main(void) {
    coupled_workspace_t workspace;
    float a[3] = {5}, b[3] = {6}, rows[24] = {7};
    assert(coupled_run(0, NULL, NULL, NULL, a, b, rows, &workspace) != 0);
    assert(coupled_run(9, NULL, NULL, NULL, a, b, rows, &workspace) != 0);
    assert(a[0] == 5 && b[0] == 6 && rows[0] == 7);
    return 0;
}
""",
        encoding="ascii",
    )
    _run_c(_compiler(False)[0], source)


@pytest.mark.parametrize(
    "reason",
    [
        "capture",
        "shape",
        "state",
        "unknown",
        "legacy",
        "bad_axis",
        "coincidence",
        "alias",
    ],
)
def test_direct_scan_declines_unproved_layouts(reason: str) -> None:
    model = _coupled("time")
    graph = model.graph
    scan = graph.node[0]
    if reason == "capture":
        body = next(a.g for a in scan.attribute if a.name == "body")
        body.node.append(helper.make_node("Shape", ["x"], ["seen"]))
    elif reason == "shape":
        graph.node.insert(0, helper.make_node("Shape", ["x"], ["seen"]))
    elif reason == "state":
        graph.input[0].type.tensor_type.shape.dim[0].dim_param = "time"
    elif reason == "unknown":
        graph.output[-1].type.tensor_type.shape.dim[0].ClearField("dim_param")
    elif reason == "legacy":
        model.opset_import[0].version = 8
    elif reason in ("bad_axis", "coincidence"):
        axis = 3 if reason == "bad_axis" else 1
        scan.attribute.append(helper.make_attribute("scan_input_axes", [axis]))
    elif reason == "alias":
        scan.input[0] = "x"
    dims = resolve_runtime_dims({"time": 3}, {})
    assert direct_scan(load_model(model), dims, prefix=None, dim_bindings={}) is None


def test_unproved_scan_still_checks_the_complete_family(tmp_path: Path) -> None:
    model = _coupled("time")
    model.graph.output[-1].type.tensor_type.shape.dim[0].ClearField("dim_param")
    with patch.object(api, "specialize", wraps=specialize) as fallback:
        result = compile_onnx(model, tmp_path, runtime_dims={"time": 5})
    fallback.assert_called_once()
    native = result.load()
    zero = np.zeros(3, dtype=np.float32)
    for count in range(1, 6):
        x = np.arange(count * 3, dtype=np.float32).reshape(count, 3)
        actual = native.run(s=zero, t=zero, x=x)
        a, b = zero, zero
        history = []
        for sample in x:
            history.append(a)
            a, b = b + sample, a - sample
        np.testing.assert_array_equal(actual["ys"], history[::-1])
