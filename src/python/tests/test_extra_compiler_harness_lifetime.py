"""Exercise the shared library lifetime in a separate interpreter."""

from __future__ import annotations

import copy
import ctypes
import gc
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto as T, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx, harness
from fnnx.extras.compilers.c.string_view import StringView


def _mapped(path: Path) -> bool:
    return str(path) in Path("/proc/self/maps").read_text()


def _model() -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Sub", ["x", "y"], ["diff"]),
                helper.make_node("Abs", ["diff"], ["out"]),
            ],
            "scratch",
            [
                helper.make_tensor_value_info(name, T.FLOAT, ["N", 16])
                for name in ("x", "y")
            ],
            [helper.make_tensor_value_info("out", T.FLOAT, ["N", 16])],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


def _exercise(tmp_path: Path) -> None:
    model = _model()
    for rows in [7, 11, 7, 11]:
        x = np.arange(rows * 16, dtype=np.float32).reshape(rows, 16)
        y = x[::-1].copy()
        expected = np.abs(x - y)
        native = compile_onnx(model, tmp_path, dim_bindings={"N": rows}).load()
        path = native.library_path
        assert _mapped(path)
        view = native.run(x=x, y=y)["out"][:, 2:]
        copied = copy.copy(native)
        call = copied._entry.call
        workspace = copied.allocate_workspace()
        del native
        gc.collect()
        assert _mapped(path)
        np.testing.assert_array_equal(copied.run(x=x, y=y)["out"], expected)
        del copied
        direct = np.empty_like(x)
        assert call(x.ctypes.data, y.ctypes.data, direct.ctypes.data, workspace) == 0
        del call
        assert not _mapped(path)
        assert not path.parent.exists()
        np.testing.assert_array_equal(view, expected[:, 2:])
        np.testing.assert_array_equal(direct, expected)
        np.testing.assert_array_equal(
            x, np.arange(rows * 16, dtype=np.float32).reshape(rows, 16)
        )
        np.testing.assert_array_equal(y, x[::-1])

    native = compile_onnx(model, tmp_path, dim_bindings={"N": rows}).load()
    path = native.library_path
    independent = ctypes.CDLL(str(path))
    entry = independent[native.report["entrypoint"]["symbol"]]
    workspace = native.allocate_workspace()
    entry.argtypes = [ctypes.c_void_p] * 4
    entry.restype = ctypes.c_int
    del native
    gc.collect()
    assert _mapped(path)
    assert entry(x.ctypes.data, y.ctypes.data, direct.ctypes.data, workspace) == 0
    np.testing.assert_array_equal(direct, expected)


def _sequence_views(tmp_path: Path) -> None:
    x = np.arange(4, dtype=np.int32)
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("SequenceConstruct", ["x", "fixed"], ["seq"])],
            "borrowed",
            [helper.make_tensor_value_info("x", T.INT32, [4])],
            [helper.make_tensor_sequence_value_info("seq", T.INT32, [4])],
            initializer=[numpy_helper.from_array(x + 7, "fixed")],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    native = compile_onnx(model, tmp_path).load()
    path = native.library_path
    source, constant = native.run(x=x)["seq"]
    del native
    x.fill(-1)
    assert not _mapped(path)
    np.testing.assert_array_equal(source, [0, 1, 2, 3])
    np.testing.assert_array_equal(constant, [7, 8, 9, 10])


def _string_views(tmp_path: Path) -> None:
    value = np.array(["model text"], dtype=object)
    model = helper.make_model(
        helper.make_graph(
            [],
            "static_text",
            [],
            [helper.make_tensor_value_info("text", T.STRING, [1])],
            initializer=[numpy_helper.from_array(value, "text")],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    artifact = compile_onnx(model, tmp_path)
    native = artifact.load()
    path = native.library_path
    owned = native.run()["text"]
    del native
    gc.collect()
    assert not _mapped(path)
    np.testing.assert_array_equal(owned, value)

    for direct in (True, False):
        native = artifact.load()
        path = native.library_path
        raw = (
            getattr(native._library, native.report["entrypoint"]["symbol"])
            if direct
            else native._entry.call
        )
        workspace = native.allocate_workspace()
        view = StringView()
        del native
        assert raw(ctypes.byref(view), workspace) == 0
        del raw
        gc.collect()
        assert _mapped(path)
        assert ctypes.string_at(view.data, view.length) == b"model text"


@pytest.mark.parametrize(
    ("system", "runtime"), [("darwin", "cpython"), ("linux", "pypy")]
)
def test_unsupported_runtime_preserves_mappings(
    monkeypatch: pytest.MonkeyPatch, system: str, runtime: str
) -> None:
    monkeypatch.setattr(
        harness,
        "sys",
        SimpleNamespace(platform=system, implementation=SimpleNamespace(name=runtime)),
    )
    library = object.__new__(harness._MappedLibrary)
    assert harness._release_on_collection(library, 0) is None


@pytest.mark.skipif(
    sys.implementation.name != "cpython"
    or not sys.platform.startswith("linux")
    or platform.libc_ver()[0] != "glibc"
    or not Path("/proc/self/maps").exists()
    or not any(shutil.which(name) for name in harness.COMPILER_CANDIDATES)
    or hasattr(ctypes.CDLL, "close")
    or hasattr(ctypes.CDLL, "__del__")
    or not hasattr(ctypes.CDLL(None), "dlclose"),
    reason="requires CPython, Linux glibc dynamic loader and C compiler",
)
def test_generated_libraries_release_only_after_last_use(tmp_path: Path) -> None:
    process = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), str(tmp_path)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr


if __name__ == "__main__":
    _exercise(Path(sys.argv[1]))
    _string_views(Path(sys.argv[1]))
    _sequence_views(Path(sys.argv[1]))
