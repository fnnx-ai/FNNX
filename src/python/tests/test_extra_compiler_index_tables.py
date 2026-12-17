import ctypes
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper

from fnnx.extras.compilers.c import compile_bundle, compile_onnx
from fnnx.extras.compilers.c.onnx.codegen import build_program
from fnnx.extras.compilers.c.onnx.frontend import prepare_model
from fnnx.extras.compilers.c.onnx.loader import load_model
from fnnx.extras.compilers.c.onnx.memory import share_index_tables

from test_extra_compiler_bundle import _Node, _manifest_tensor, _spec, _write_bundle
from test_extra_compiler_target_abi import _compiler


def _transposes(batch: str | int, depth: int, name: str = "x") -> ModelProto:
    names = [name, *(f"p{i}" for i in range(1, depth)), "y"]
    shape = [batch, 3, 5]
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Transpose", [a], [b], perm=[0, 2, 1])
                for a, b in zip(names[:-1], names[1:], strict=True)
            ],
            "axes",
            [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)],
            [
                helper.make_tensor_value_info(
                    "y", TensorProto.FLOAT, shape if depth % 2 == 0 else [batch, 5, 3]
                )
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


@pytest.mark.parametrize("bits32", [False, True])
def test_shared_tables_use_target_index_widths(tmp_path: Path, bits32: bool) -> None:
    artifact = compile_onnx(_transposes(2, 19, "axes_indices_0"), tmp_path)
    memory = artifact.report["memory"]
    host_bytes = 6 * ctypes.sizeof(ctypes.c_size_t) + 12 * ctypes.sizeof(
        ctypes.c_ssize_t
    )
    assert memory["weights_bytes"] == host_bytes
    assert memory["index_tables"] == {
        "tables": 6,
        "entries": {"size_t": 6, "ptrdiff_t": 12},
        "host_bytes": host_bytes,
    }
    header = artifact.header_path.read_text()
    assert header.count("static const ptrdiff_t ") == 4
    assert header.count("static const size_t ") == 2
    assert "static const size_t axes_indices_0[" not in header
    expected = 18 * 4 if bits32 else host_bytes
    source = tmp_path / "layout.c"
    source.write_text(
        f"""
#include "axes.h"
typedef char check_weights[AXES_WEIGHTS_BYTES == {expected} ? 1 : -1];
typedef char check_storage[AXES_STATIC_BYTES == AXES_ARENA_BYTES + {expected} ? 1 : -1];
""",
        encoding="ascii",
    )
    subprocess.run([*_compiler(bits32), str(source)], check=True)
    data = np.arange(30, dtype=np.float32).reshape(2, 3, 5)
    result = artifact.load().run(axes_indices_0=data)["y"]
    np.testing.assert_array_equal(result, data.transpose(0, 2, 1))


def test_runtime_extents_stay_dynamic_across_pipeline_nodes(tmp_path: Path) -> None:
    model = _transposes("batch", 20)
    spec = _spec(["batch", 3, 5])
    nodes = [
        _Node(f"layer{i}", model, (f"v{i}",), (f"v{i + 1}",), (spec,), (spec,))
        for i in range(2)
    ]
    bundle = _write_bundle(
        tmp_path / "chain.fnnx",
        nodes,
        [_manifest_tensor("v0")],
        [_manifest_tensor("v2")],
    )
    artifact = compile_bundle(bundle, tmp_path / "out", runtime_dims={"batch": 5})
    tables = artifact.report["memory"]["index_tables"]
    assert tables["tables"] == 4
    assert tables["entries"] == {"ptrdiff_t": 12}
    native = artifact.load()
    for batch in (3, 1, 5, 2, 4):
        data = np.arange(batch * 15, dtype=np.float32).reshape(batch, 3, 5)
        np.testing.assert_array_equal(native.run(v0=data)["v2"], data)
        np.testing.assert_array_equal(native.run_node("layer1", {"x": data})["y"], data)


@pytest.mark.parametrize("batch,depth", [(0, 20), (2, 1), (2, 3)])
def test_empty_and_small_models_do_not_gain_tables(
    tmp_path: Path, batch: int, depth: int
) -> None:
    artifact = compile_onnx(_transposes(batch, depth), tmp_path)
    assert artifact.report["memory"]["weights_bytes"] == 0
    assert "index_tables" not in artifact.report["memory"]
    data = np.arange(batch * 15, dtype=np.float32).reshape(batch, 3, 5)
    expected = data if depth % 2 == 0 else data.transpose(0, 2, 1)
    np.testing.assert_array_equal(artifact.load().run(x=data)["y"], expected)


def test_literal_text_and_variable_expressions_are_untouched() -> None:
    model = _transposes(2, 20)
    program = build_program(prepare_model(load_model(model)))
    extra = (
        "/* (const size_t[]){123u} */",
        'puts("(const size_t[]){123u}");',
        "consume((const size_t[]){1u, runtime});",
    )
    rewritten = share_index_tables(replace(program, body=(*program.body, *extra)))
    assert len(rewritten.index_tables) == 6
    assert rewritten.body[-len(extra) :] == extra


def test_repeated_small_shape_literals_share_tables(tmp_path: Path) -> None:
    artifact = compile_onnx(_transposes(2, 4), tmp_path)
    assert artifact.report["memory"]["index_tables"]["tables"] == 6
    data = np.arange(30, dtype=np.float32).reshape(2, 3, 5)
    np.testing.assert_array_equal(artifact.load().run(x=data)["y"], data)
