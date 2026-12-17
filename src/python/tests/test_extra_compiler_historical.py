"""Optional replay of the archived ONNX releases predating model.onnx node tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

pytest.importorskip("onnx")

import numpy as np
from onnx_archives import MANIFEST, Release, fetch, inventory, read_files
from onnx_replay import decode, group_files

from fnnx.extras.compilers.c import CompileError, compile_onnx

_ARCHIVES = os.environ.get("FNNX_ONNX_ARCHIVES")
if not _ARCHIVES:
    pytest.skip(
        "Set FNNX_ONNX_ARCHIVES to the ONNX sdist directory", allow_module_level=True
    )

_RELEASES: dict[str, Release] = json.loads(MANIFEST.read_text())
_REJECTIONS = {
    "1.1.1/model/pytorch-operator/test_operator_equal": (
        "Equal",
        "Equal-1 requires a bool output, but the model declares int8",
    ),
    "1.1.1/model/pytorch-operator/test_operator_non_float_params": (
        "Add",
        "Add-1 does not accept int64 inputs",
    ),
    **{
        f"1.1.1/node/test_thresholdedrelu{suffix}": (
            "ThresholdedRelu",
            "ThresholdedRelu first appears in opset 10",
        )
        for suffix in ("", "_default", "_example")
    },
}


def _marks(case: str) -> tuple[pytest.MarkDecorator, ...]:
    if case not in _REJECTIONS:
        return ()
    operator, reason = _REJECTIONS[case]
    return (
        pytest.mark.xfail(
            reason=reason,
            strict=True,
            raises=pytest.RaisesExc(CompileError, match=operator),
        ),
    )


_CASES: dict[str, tuple[int, dict[str, bytes]]] = {}
for _release, _entry in _RELEASES.items():
    if "bare_opset" not in _entry:
        continue
    _archive = fetch(_entry, Path(_ARCHIVES), offline=True)
    _files = group_files(read_files(_archive), early=True)
    assert len(_files) == _entry["count"]
    assert inventory(_files) == _entry["ids_sha256"]
    for _key, _data in _files.items():
        _case = f"{_release}/{_key.rsplit('/', 1)[0]}"
        _CASES[_case] = (_entry["bare_opset"], _data)
assert _REJECTIONS.keys() <= _CASES.keys()


@pytest.mark.parametrize(
    "case", [pytest.param(key, id=key, marks=_marks(key)) for key in sorted(_CASES)]
)
def test_historical_backend(case: str, tmp_path: Path) -> None:
    opset, files = _CASES[case]
    fixture = decode(files, opset)
    model = fixture.model
    weights = {v.name for v in model.graph.initializer}
    names = [v.name for v in model.graph.input if v.name not in weights]
    for inputs, expected in fixture.datasets:
        assert expected
        feeds = dict(zip(names, inputs, strict=True))
        actual = compile_onnx(model, tmp_path).load().run(feeds)
        # Both original runners use this argument order, zero atol and no dtype assertion.
        np.testing.assert_equal(len(expected), len(actual))
        for reference, output in zip(expected, model.graph.output, strict=True):
            np.testing.assert_allclose(reference, actual[output.name], rtol=1e-3)
