from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("onnx")

import numpy as np
from onnx import TensorProto, helper, numpy_helper

import onnx_archives as archives
import onnx_replay as replay
import run_onnx_history as history

URL = "https://files.pythonhosted.org/packages/onnx-test.whl"


def test_archive_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = b"good"
    pin: archives.Release = {"url": URL, "sha256": hashlib.sha256(data).hexdigest()}
    with pytest.raises(ValueError, match="Missing"):
        archives.fetch(pin, tmp_path, offline=True)
    target = tmp_path / "onnx-test.whl"
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="corrupt"):
        archives.fetch(pin, tmp_path, offline=True)

    responses = iter([b"truncated", data])

    def download(url: str, timeout: int) -> io.BytesIO:
        assert url == URL
        return io.BytesIO(next(responses))

    monkeypatch.setattr(archives, "urlopen", download)
    with pytest.raises(ValueError, match="SHA-256"):
        archives.fetch(pin, tmp_path, offline=False)
    assert target.read_bytes() == b"corrupt"
    assert archives.fetch(pin, tmp_path, offline=False).read_bytes() == data
    assert archives.fetch(pin, tmp_path, offline=False) == target
    assert archives.fetch(pin, tmp_path, offline=True) == target


def test_read_only_bundled_fixtures(tmp_path: Path) -> None:
    wheel = tmp_path / "onnx-test.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("onnx/__init__.py", "raise RuntimeError")
        archive.writestr("outside/model.onnx", b"unrelated")
        archive.writestr(archives.DATA + "node/test_a/model.onnx", b"graph")
        archive.writestr(archives.DATA + "real/test_b/data.json", b"{}")
    files = archives.read_files(wheel)
    assert len(files) == 2
    assert replay.group_files(files, early=False) == {
        "OnnxBackendNodeModelTest::test_a_cpu": {"model.onnx": b"graph"}
    }


def test_fingerprint_includes_opset_and_all_test_data() -> None:
    files = {"node.pb": b"node", "output_0.pb": b"answer", "data.json": b"{}"}
    key = replay._fingerprint(files, 2)
    assert key == replay._fingerprint(dict(reversed(list(files.items()))), 2)
    assert key != replay._fingerprint(files, 4)
    for name in files:
        assert key != replay._fingerprint(files | {name: b"changed"}, 2)


def test_inventory_detects_replaced_case() -> None:
    pin: archives.Release = {
        "url": URL,
        "sha256": "unused",
        "count": 2,
        "ids_sha256": archives.inventory(["a", "b"]),
        "failures": [],
    }
    with pytest.raises(ValueError, match="inventory"):
        history.classify(pin, {"a": {"error": ""}, "c": {"error": ""}})


def test_report_detects_regression_even_with_same_score(tmp_path: Path) -> None:
    rows = {
        "a": dict(standard_import="2", ml_import="", source="bare", error="failed"),
        "b": dict(standard_import="", ml_import="1", source="explicit", error=""),
    }
    pin: archives.Release = {
        "url": URL,
        "sha256": "unused",
        "count": 2,
        "ids_sha256": archives.inventory(rows),
        "failures": ["b"],
    }
    (tmp_path / "1.0.0.json").write_text(json.dumps(rows))
    assert history.report({"1.0.0": pin}, tmp_path, tmp_path, probe=False) == 1
    with (tmp_path / "cases.csv").open() as details:
        assert [r["change"] for r in csv.DictReader(details)] == ["lost", "gained"]
    with (tmp_path / "by_import.csv").open() as imports:
        counts = {
            (r["domain"], r["opset"]): r["cases"] for r in csv.DictReader(imports)
        }
    assert counts == {
        ("ai.onnx", "no_standard_import"): "1",
        ("ai.onnx", "1"): "0",
        ("ai.onnx", "2"): "1",
        ("ai.onnx.ml", "1"): "1",
    }


def test_probe_creates_separate_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "releases.json"
    manifest.write_text('{"1.0.0": {}}')
    monkeypatch.setattr(history, "MANIFEST", manifest)
    wheel = tmp_path / "onnx-test.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(archives.DATA + "simple/test_a/model.onnx", b"graph")
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()

    def discover(version: str) -> archives.Release:
        assert version == "1.24.0"
        return {"url": URL, "sha256": digest}

    def run(
        releases: dict[str, archives.Release],
        paths: dict[str, Path],
        directory: Path,
        jobs: int,
        offline: bool,
    ) -> None:
        assert releases["1.24.0"]["generated_nodes"]
        assert paths == {"1.24.0": wheel}
        row = dict(
            standard_import="28", ml_import="", source="explicit", error="mismatch"
        )
        (directory / "1.24.0.json").write_text(
            json.dumps({"test_a": row, "test_b": row | {"error": ""}})
        )

    monkeypatch.setattr(history, "discover", discover)
    monkeypatch.setattr(history, "replay", run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "history",
            "--probe",
            "1.24.0",
            "--cache-dir",
            str(tmp_path),
            "--output",
            str(tmp_path),
        ],
    )
    assert history.main() == 0
    candidate = json.loads((tmp_path / "candidate.json").read_text())
    assert candidate["1.24.0"]["failures"] == ["test_a"]
    assert candidate["1.24.0"]["ids_sha256"] == archives.inventory(["test_a", "test_b"])
    assert candidate["1.0.0"] == {}
    assert manifest.read_text() == '{"1.0.0": {}}'


@pytest.mark.skipif(not shutil.which("cc"), reason="requires a C compiler")
def test_replay_checks_each_dataset_with_symbolic_inputs() -> None:
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])],
        "identity",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch"])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    files = {"model.onnx": model.SerializeToString()}
    with pytest.raises(ValueError, match="No datasets"):
        replay.decode(files, None)
    for i in range(2):
        data = numpy_helper.from_array(
            np.arange(i + 1, dtype=np.float32)
        ).SerializeToString()
        files[f"test_data_set_{i}/input_0.pb"] = data
        files[f"test_data_set_{i}/output_0.pb"] = data
    assert replay._archived_result(files, None)["error"] == ""
    files["test_data_set_1/output_0.pb"] = files["test_data_set_0/output_0.pb"]
    assert replay._archived_result(files, None)["error"]
    del files["test_data_set_1/output_0.pb"]
    with pytest.raises(KeyError, match="output_0"):
        replay.decode(files, None)


def test_probe_refuses_empty_success_set(tmp_path: Path) -> None:
    pin: archives.Release = {"url": URL, "sha256": "unused"}
    (tmp_path / "1.24.0.json").write_text(json.dumps({"test_a": {"error": "failed"}}))
    with pytest.raises(ValueError, match="No passing cases"):
        history.report({"1.24.0": pin}, tmp_path, tmp_path, probe=True)
    assert "failures" not in pin


def test_sampling_replay_has_independent_reproducible_streams() -> None:
    first = replay._ReplayRng()
    second = replay._ReplayRng()
    draws = [first(None, i) for i in range(3)]
    assert draws == [second(None, i) for i in range(3)]
    seeded = [first(-2.5, i) for i in range(3)]
    assert seeded == [first(-2.5, i) for i in range(3)]
    assert seeded != draws
    assert all(0 <= draw < 1 for draw in seeded)
