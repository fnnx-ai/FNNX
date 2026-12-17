"""Optional replay of the archived ONNX releases predating model.onnx node tests."""

from __future__ import annotations

import hashlib
import io
import os
import tarfile
from pathlib import Path

import pytest

pytest.importorskip("onnx")

import numpy as np
from onnx import ModelProto, NodeProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import CompileError, compile_onnx

_ARCHIVES = os.environ.get("FNNX_ONNX_ARCHIVES")
if not _ARCHIVES:
    pytest.skip(
        "Set FNNX_ONNX_ARCHIVES to the ONNX sdist directory", allow_module_level=True
    )

# Release, opset for bare nodes, number of cases, SHA-256 of the original sdist.
_RELEASES = {
    "1.0.0": (
        2,
        78,
        "41f02eb3fe2b74f25c14cedf8b387c2b2889263774393e3104b6d8d4f7ea993f",
    ),
    "1.1.1": (
        4,
        265,
        "44c9a09f4d9dc7b5c1df1e7202afa7756e1d90aea2ae8f3bad57655f95f4ba88",
    ),
}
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


def _fixtures(
    directory: Path, release: str, digest: str
) -> dict[str, dict[str, bytes]]:
    payload = (directory / f"onnx-{release}.tar.gz").read_bytes()
    assert hashlib.sha256(payload).hexdigest() == digest, (
        f"Unexpected ONNX {release} archive"
    )
    prefix = f"onnx-{release}/onnx/backend/test/data/"
    cases: dict[str, dict[str, bytes]] = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        for member in archive:
            if not (
                member.isfile()
                and member.name.startswith(prefix)
                and member.name.endswith((".pb", ".onnx"))
            ):
                continue
            folder, _, name = member.name[len(prefix) :].rpartition("/")
            # Each pinned case contains exactly one set of tensor files.
            case = folder.partition("/test_data_set_")[0]
            files = cases.setdefault(f"{release}/{case}", {})
            assert name not in files
            stream = archive.extractfile(member)
            assert stream is not None
            with stream:
                files[name] = stream.read()
    return cases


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
for _release, (_opset, _count, _digest) in _RELEASES.items():
    _files = _fixtures(Path(_ARCHIVES), _release, _digest)
    assert len(_files) == _count
    _CASES.update({key: (_opset, files) for key, files in _files.items()})
assert _REJECTIONS.keys() <= _CASES.keys()


def _tensors(files: dict[str, bytes], role: str) -> list[np.ndarray]:
    count = sum(name.startswith(f"{role}_") for name in files)
    return [
        numpy_helper.to_array(TensorProto.FromString(files[f"{role}_{i}.pb"]))
        for i in range(count)
    ]


@pytest.mark.parametrize(
    "case", [pytest.param(key, id=key, marks=_marks(key)) for key in sorted(_CASES)]
)
def test_historical_backend(case: str, tmp_path: Path) -> None:
    opset, files = _CASES[case]
    inputs = _tensors(files, "input")
    expected = _tensors(files, "output")
    assert expected
    if "node.pb" in files:
        node = NodeProto.FromString(files["node.pb"])
        names = [name for name in node.input if name]
        info = [
            helper.make_tensor_value_info(
                name, helper.np_dtype_to_tensor_dtype(value.dtype), value.shape
            )
            for name, value in zip(names, inputs, strict=True)
        ]
        outputs = [
            helper.make_empty_tensor_value_info(name) for name in node.output if name
        ]
        model = helper.make_model(
            helper.make_graph([node], "node", info, outputs),
            opset_imports=[helper.make_opsetid("", opset)],
        )
    else:
        model = ModelProto.FromString(
            files["model.pb" if "model.pb" in files else "model.onnx"]
        )
        weights = {v.name for v in model.graph.initializer}
        names = [v.name for v in model.graph.input if v.name not in weights]

    feeds = dict(zip(names, inputs, strict=True))
    actual = compile_onnx(model, tmp_path).load().run(feeds)
    # Both original runners use this argument order, zero atol and no dtype assertion.
    np.testing.assert_equal(len(expected), len(actual))
    for reference, output in zip(expected, model.graph.output, strict=True):
        np.testing.assert_allclose(reference, actual[output.name], rtol=1e-3)
