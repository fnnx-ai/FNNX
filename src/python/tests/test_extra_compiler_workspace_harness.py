from __future__ import annotations

import ctypes
import gc
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fnnx.extras.compilers.c import HarnessError, harness, load_compiled
from fnnx.extras.compilers.c.sequence_view import (
    SequenceView,
    TensorView,
    pack_sequence,
)

pytestmark = pytest.mark.skipif(
    not any(shutil.which(name) for name in harness.COMPILER_CANDIDATES),
    reason="no system C compiler available",
)

_HEADER = """
#include <stddef.h>
typedef struct { double cells[64]; } probe_workspace_t;
#define PROBE_WORKSPACE_BYTES sizeof(probe_workspace_t)
#define PROBE_WORKSPACE_ALIGNMENT 64

int probe_run(const double *x, double *out, probe_workspace_t *workspace) {
    if (!workspace) return 7;
    workspace->cells[63] = x ? *x : -1;
    *out = workspace->cells[63] + 1;
    return 0;
}

int probe_node(const double *x, double *out, probe_workspace_t *workspace) {
    if (!workspace) return 7;
    workspace->cells[0] = x ? *x : -1;
    *out = 2 * workspace->cells[0];
    return 0;
}
"""


def _artifact(tmp_path: Path, header: str = _HEADER, *, workspace: bool = True) -> Path:
    tensor = {"dtype": "float64", "shape": [1]}
    fields = {
        "inputs": [{**tensor, "name": "x", "nullable": True}],
        "outputs": [{**tensor, "name": "out"}],
    }
    report: dict[str, Any] = {
        "header": "probe.h",
        "prefix": "probe",
        "entrypoint": {**fields, "symbol": "probe_run"},
        "nodes": [{**fields, "symbol": "probe_node", "id": "double"}],
    }
    if workspace:
        # Simulate a report produced on a different ABI.
        report["workspace"] = {"host_bytes": 1, "host_alignment": 1}
    (tmp_path / "probe.h").write_text(header)
    path = tmp_path / "probe_report.json"
    path.write_text(json.dumps(report))
    return path


def test_raw_workspace_uses_compiled_layout_and_keeps_storage_alive(
    tmp_path: Path,
) -> None:
    model = load_compiled(_artifact(tmp_path))
    assert model.workspace_bytes == 64 * ctypes.sizeof(ctypes.c_double)
    assert model.workspace_alignment == 64
    workspace = model.allocate_workspace()
    assert ctypes.sizeof(workspace) == model.workspace_bytes
    assert ctypes.addressof(workspace) % model.workspace_alignment == 0
    assert model.run()["out"][0] == 0
    assert model.run_node("double", x=None)["out"][0] == -2

    call = model._entry.call
    del model
    gc.collect()
    output = np.array([3.0])
    with pytest.raises(TypeError):
        call(None, output.ctypes.data)
    assert call(None, output.ctypes.data, None) == 7
    assert output[0] == 3
    for value in (5.0, -9.0):
        x = np.array([value])
        assert call(x.ctypes.data, output.ctypes.data, workspace) == 0
        assert output[0] == value + 1


def test_model_and_node_have_disjoint_overlapping_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = load_compiled(_artifact(tmp_path))
    barrier = threading.Barrier(4, timeout=10)
    addresses: list[int] = []

    def synchronize(entry: harness._Entrypoint) -> None:
        call = entry.call

        def invoke(*args: Any, **kwargs: Any) -> int:
            addresses.append(ctypes.addressof(args[-1]))
            barrier.wait()
            return call(*args, **kwargs)

        monkeypatch.setattr(entry, "call", invoke)

    synchronize(model._entry)
    synchronize(model._nodes["double"])

    def run(index: int) -> float:
        x = np.array([float(index)])
        result = model.run(x=x) if index % 2 else model.run_node("double", x=x)
        return float(result["out"][0])

    with ThreadPoolExecutor(max_workers=4) as executor:
        assert list(executor.map(run, range(4))) == [0, 2, 4, 4]
    addresses.sort()
    assert all(p % model.workspace_alignment == 0 for p in addresses)
    assert all(b - a >= model.workspace_bytes for a, b in zip(addresses, addresses[1:]))


@pytest.mark.parametrize(
    ("header", "workspace"),
    [
        (_HEADER, False),
        ("int probe_run(void) { return 1; }", True),
        (_HEADER.replace("ALIGNMENT 64", "ALIGNMENT 0"), True),
        (_HEADER.replace("sizeof(probe_workspace_t)", "0"), True),
        (_HEADER.replace("sizeof(probe_workspace_t)", "((size_t)-1)"), True),
    ],
)
def test_incompatible_workspace_contract_fails_at_load(
    tmp_path: Path, header: str, workspace: bool
) -> None:
    with pytest.raises(HarnessError, match="workspace"):
        load_compiled(_artifact(tmp_path, header, workspace=workspace))


def test_legacy_pair_keeps_its_original_call_signature(tmp_path: Path) -> None:
    header = """
int probe_run(const double *x, double *out) { *out = *x + 1; return 0; }
int probe_node(const double *x, double *out) { *out = 2 * *x; return 0; }
"""
    model = load_compiled(_artifact(tmp_path, header, workspace=False))
    assert model.workspace_bytes == 0
    with pytest.raises(HarnessError, match="Legacy"):
        model.allocate_workspace()
    x = np.array([3.0])
    assert model.run(x=x)["out"][0] == 4
    assert model.run_node("double", x=x)["out"][0] == 6


@pytest.mark.parametrize("strings", [True, False])
def test_query_and_fill_share_one_workspace_and_outputs_outlive_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strings: bool
) -> None:
    pytest.importorskip("onnx")
    from fnnx.extras.compilers.c import compile_onnx
    from test_extra_compiler_sequence_map import _model
    from test_extra_compiler_strings import _normalizers

    model = compile_onnx(
        _normalizers() if strings else _model("Shape"), tmp_path
    ).load()
    assert model.workspace_bytes == model.workspace_alignment == 1
    workspaces: list[ctypes.Array[ctypes.c_char]] = []
    call = model._entry.call

    def track(*args: Any, **kwargs: Any) -> int:
        workspaces.append(args[-1])
        return call(*args, **kwargs)

    monkeypatch.setattr(model._entry, "call", track)
    if strings:
        output = model.run(x=["Drop", "a\x00B", ""])["upper"]
        model.run(x=["other"] * 3)
    else:
        output = model.run(first=[np.empty((2, 0)), np.empty(())])["result"]
        model.run(first=[])
    assert len(workspaces) == 4
    assert workspaces[0] is workspaces[1]
    assert workspaces[2] is workspaces[3]
    assert workspaces[0] is not workspaces[2]
    workspaces.clear()
    gc.collect()
    if strings:
        np.testing.assert_array_equal(output, np.array(["A\x00B", ""], object))
    else:
        np.testing.assert_array_equal(output[0], [2, 0])
        np.testing.assert_array_equal(output[1], [])


def test_misaligned_contiguous_inputs_are_aligned_before_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = load_compiled(_artifact(tmp_path))
    call = model._entry.call
    pointers: list[int] = []

    def check_alignment(pointer: int, *args: Any, **kwargs: Any) -> int:
        assert pointer % ctypes.alignment(ctypes.c_double) == 0
        pointers.append(pointer)
        return call(pointer, *args, **kwargs)

    monkeypatch.setattr(model._entry, "call", check_alignment)
    misaligned = np.ndarray((1,), np.float64, buffer=bytearray(9), offset=1)
    misaligned[:] = 1.5
    assert misaligned.flags.c_contiguous and not misaligned.flags.aligned
    assert model.run(x=misaligned)["out"][0] == 2.5
    aligned = misaligned.copy()
    assert model.run(x=aligned)["out"][0] == 2.5
    assert pointers[1] == aligned.ctypes.data


@pytest.mark.parametrize("count", [0, 3])
def test_misaligned_sequence_inputs_preserve_shape_and_alignment(count: int) -> None:
    misaligned = np.ndarray(
        (count,), np.float64, buffer=bytearray(8 * count + 1), offset=1
    )
    misaligned[:] = np.arange(count)
    owners: list[Any] = []
    data = pack_sequence("x", [misaligned], misaligned.dtype, owners)
    view = SequenceView.from_address(data.ctypes.data)
    tensor = TensorView.from_address(view.items)
    assert tensor.data % ctypes.alignment(ctypes.c_double) == 0
    assert ctypes.c_int64.from_address(tensor.shape).value == count
    assert ctypes.string_at(tensor.data, count * 8) == misaligned.tobytes()
