import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper
from test_extra_compiler_loop_state import _check, _coupled, _inputs
from test_extra_compiler_strings import _run_c
from test_extra_compiler_target_abi import _compiler

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError


def _sample_history() -> ModelProto:
    tensor = helper.make_tensor_value_info
    row = TensorProto.FLOAT
    integer = TensorProto.INT64
    flag = TensorProto.BOOL
    body = helper.make_graph(
        [
            helper.make_node("Identity", ["active"], ["again"]),
            helper.make_node("Gather", ["values", "iteration"], ["sample"], axis=0),
        ],
        "fetch",
        [tensor("iteration", integer, []), tensor("active", flag, [])],
        [tensor("again", flag, []), tensor("sample", row, [3])],
    )
    loop = helper.make_node("Loop", ["count", "enabled"], ["history"], body=body)
    return helper.make_model(
        helper.make_graph(
            [loop],
            "record",
            [
                tensor("count", integer, []),
                tensor("enabled", flag, []),
                tensor("values", row, ["time", 3]),
            ],
            [tensor("history", row, ["time", 3])],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


@pytest.mark.parametrize("runtime", [False, True])
def test_loop_checks_explicit_scan_length_before_rows_and_at_exit(
    tmp_path: Path, runtime: bool
) -> None:
    model = _sample_history()
    artifact = (
        compile_onnx(model, tmp_path, runtime_dims={"time": 8})
        if runtime
        else compile_onnx(model, tmp_path, dim_bindings={"time": 8})
    )
    output = artifact.report["entrypoint"]["outputs"][0]
    assert output["shape"] == [8, 3]
    assert "length_parameter" not in output
    native = artifact.load()
    for steps in (8, 2, 1, 5, 6, 8) if runtime else (8,):
        values = np.arange(steps * 3, dtype=np.float32).reshape(steps, 3)
        for count, active in ((steps + 1, True), (steps - 1, True), (steps, False)):
            with pytest.raises(HarnessError, match="status 1"):
                native.run(
                    count=np.array(count, np.int64),
                    enabled=np.array(active),
                    values=values,
                )
        result = native.run(
            count=np.array(steps, np.int64), enabled=np.array(True), values=values
        )
        np.testing.assert_array_equal(result["history"], values)


def test_loop_unbound_symbol_is_not_assumed_to_be_one(tmp_path: Path) -> None:
    with pytest.raises(CompileError, match="Loop"):
        compile_onnx(_sample_history(), tmp_path)


def _bounded_history(
    limit: int, width: int = 4, *, conditional: bool = True
) -> ModelProto:
    model = _coupled(width, limit)
    graph = model.graph
    del graph.input[0]
    graph.initializer.append(
        helper.make_tensor("count", TensorProto.INT64, [], [limit])
    )
    if not conditional:
        graph.node[0].input[1] = ""
    for output in graph.output[2:]:
        output.type.tensor_type.shape.dim[0].ClearField("dim_value")
    return model


@pytest.mark.parametrize("width", [0, 4])
def test_constant_trip_limit_allows_early_scan_exit(tmp_path: Path, width: int) -> None:
    artifact = compile_onnx(_bounded_history(7, width), tmp_path)
    outputs = artifact.report["entrypoint"]["outputs"]
    assert all("length_parameter" not in o for o in outputs[:2])
    for out in outputs[2:]:
        assert out["shape"] == [7, width]
        assert out["length_axis"] == 0
    native = artifact.load()
    for stop, initial in ((2, True), (0, False), (10, True), (0, True), (3, True)):
        inputs = _inputs(width, 7, stop, initial)
        del inputs["count"]
        _check(inputs, native.run(inputs), min(stop + 1, 7) if initial else 0)


@pytest.mark.parametrize(("limit", "conditional"), [(0, True), (6, False)])
def test_provably_exact_scan_length_keeps_fixed_output_abi(
    tmp_path: Path, limit: int, conditional: bool
) -> None:
    artifact = compile_onnx(_bounded_history(limit, conditional=conditional), tmp_path)
    outputs = artifact.report["entrypoint"]["outputs"]
    assert all("length_parameter" not in out for out in outputs)
    inputs = _inputs(4, limit, 0)
    del inputs["count"]
    _check(inputs, artifact.load().run(inputs), limit)


def test_scan_capacity_cannot_be_used_as_an_intermediate_length(tmp_path: Path) -> None:
    model = _bounded_history(5)
    model.graph.node.append(helper.make_node("Neg", ["product_scan"], ["negated"]))
    model.graph.output.append(
        helper.make_tensor_value_info("negated", TensorProto.FLOAT, [None, 4])
    )
    with pytest.raises(CompileError, match="Loop"):
        compile_onnx(model, tmp_path)


def test_fixed_sibling_scan_still_requires_exact_trip_count(tmp_path: Path) -> None:
    model = _bounded_history(6)
    model.graph.output[2].type.tensor_type.shape.dim[0].dim_value = 3
    artifact = compile_onnx(model, tmp_path)
    native = artifact.load()
    for stop in (5, 1, 2):
        inputs = _inputs(4, 6, stop)
        del inputs["count"]
        if stop == 2:
            _check(inputs, native.run(inputs), 3)
        else:
            with pytest.raises(HarnessError, match="status 1"):
                native.run(inputs)


def test_sized_scans_write_only_completed_rows(tmp_path: Path) -> None:
    compile_onnx(_bounded_history(7), tmp_path)
    source = tmp_path / "rows.c"
    source.write_text(
        """
#include <assert.h>
#define SWAPS_IMPLEMENTATION
#include "swaps.h"
int main(void) {
    swaps_workspace_t workspace;
    uint8_t enabled = 1;
    int64_t stop = 1;
    const float x[4] = {1, 2, 3, 4}, z[4] = {4, 3, 2, 1};
    float a[4] = {123}, b[4] = {123}, product[28], negative[28];
    size_t m = 99, n = 99;
    for (size_t i = 0; i < 28; i++) product[i] = negative[i] = 123;
    assert(swaps_run(&enabled, &stop, x, z, a, b, product, negative, &m, NULL, &workspace) != 0);
    assert(a[0] == 123 && b[0] == 123 && product[0] == 123 && negative[0] == 123 && m == 99);
    assert(swaps_run(&enabled, &stop, x, z, a, b, product, negative, &m, &n, &workspace) == 0);
    assert(m == 2 && n == 2 && product[0] == 20 && negative[4] == -5);
    for (size_t i = 8; i < 28; i++) assert(product[i] == 123 && negative[i] == 123);
    return 0;
}
""",
        encoding="ascii",
    )
    _run_c(_compiler(False)[0], source)


def test_scan_length_itself_must_fit_even_for_empty_rows(tmp_path: Path) -> None:
    command = _compiler(True)
    artifact = compile_onnx(_bounded_history(2**32, width=0), tmp_path)
    proc = subprocess.run([*command, str(artifact.header_path)], capture_output=True)
    assert proc.returncode != 0
    assert b"_length_fits_size_t" in proc.stderr
