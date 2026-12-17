import ctypes
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("onnx")

from onnx import TensorProto, helper

from fnnx.extras.compilers.c import compile_onnx, harness
from fnnx.extras.compilers.c.onnx.loop_slices import Index
from fnnx.extras.compilers.c.sequence_view import (
    SequenceBuffer,
    SequencePart,
    SequenceView,
)
from fnnx.extras.compilers.c.string_view import StringView

from test_extra_compiler_sequence_map import _model as _map
from test_extra_compiler_sequence_views import _model as _sequence
from test_extra_compiler_strings import _alias, _model, _normalizers


def _compiler(bits32: bool) -> list[str]:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        pytest.skip("requires a C compiler")
    cmd = [cc, *harness.STRICT_FLAGS, "-pedantic-errors", "-x", "c", "-fsyntax-only"]
    if bits32:
        cmd.extend(["-m32", "-ffreestanding"])
        probe = subprocess.run(
            [*cmd, "-"],
            input=b"#include <stdint.h>\n#if SIZE_MAX != UINT32_MAX\n#error expected 32-bit size_t\n#endif\n",
            capture_output=True,
        )
        if probe.returncode:
            pytest.skip("no 32-bit freestanding target")
    return cmd


@pytest.mark.parametrize("bits32", [False, True])
def test_pointer_containing_buffers_report_target_sizes(
    tmp_path: Path, bits32: bool
) -> None:
    command = _compiler(bits32)
    layouts = {
        "fnnx_string_view": (StringView, 8),
        "fnnx_sequence_view": (SequenceView, 8),
        "fnnx_sequence_part": (SequencePart, 24),
        "fnnx_sequence_buffer": (SequenceBuffer, 36),
    }
    models = {
        "views": _alias(3),
        "emptyviews": _alias(0),
        "emptybytes": _model(
            [helper.make_node("Identity", ["x"], ["y"])],
            {"x": (TensorProto.UINT8, [0])},
            {"y": (TensorProto.UINT8, [0])},
        ),
        "changes": _normalizers(),
        "joined": _model(
            [helper.make_node("StringConcat", ["x", "y"], ["z"])],
            {"x": (TensorProto.STRING, [2]), "y": (TensorProto.STRING, [])},
            {"z": (TensorProto.STRING, [2])},
        ),
        "insert": _sequence("SequenceInsert"),
        "mapped": _map("Add"),
    }
    lines = []
    observed: set[str] = set()
    for prefix, model in models.items():
        artifact = compile_onnx(model, tmp_path, prefix=prefix)
        lines.append(f'#include "{artifact.header_path.name}"')
        entry = artifact.report["entrypoint"]
        for tensor in (*entry["inputs"], *entry["outputs"]):
            c_type = tensor["c_type"]
            if c_type not in layouts:
                continue
            observed.add(c_type)
            layout, size32 = layouts[c_type]
            count = tensor["elem_count"] * tensor.get("string_parts", 1)
            assert tensor["bytes"] == count * ctypes.sizeof(layout)
            expected = count * size32 if bits32 else tensor["bytes"]
            macro = tensor["bytes_macro"]
            lines.append(f"typedef char test_{macro}[{macro} == {expected} ? 1 : -1];")
    assert observed == set(layouts)
    source = tmp_path / "abi.c"
    source.write_text("\n".join(lines) + "\n", encoding="ascii")
    subprocess.run([*command, str(source)], check=True)


@pytest.mark.parametrize(
    ("dtype", "count"), [(TensorProto.STRING, 2**29), (TensorProto.FLOAT, 2**30)]
)
def test_32bit_target_rejects_an_unrepresentable_byte_count(
    tmp_path: Path, dtype: int, count: int
) -> None:
    target = _compiler(True)
    info = helper.make_tensor_value_info("x", dtype, [count])
    model = helper.make_model(
        helper.make_graph([], "oversize", [info], [info]),
        opset_imports=[helper.make_opsetid("", 21)],
    )
    header = compile_onnx(model, tmp_path).header_path
    proc = subprocess.run([*target, str(header)], capture_output=True)
    assert proc.returncode != 0
    assert b"_fits_size_t" in proc.stderr


def test_slice_offsets_are_checked_without_narrow_size_t_comparisons(
    tmp_path: Path,
) -> None:
    command = _compiler(True)
    source = tmp_path / "bounds.c"
    source.write_text(
        f"""
#include <stdint.h>
#include <stddef.h>

int bounds(size_t i, int64_t *a, int64_t *b)
{{
    {Index(1).assign("first")}
    {Index(2**63 - 1).assign("last")}
    *a = first;
    *b = last;
    return 0;
}}
""",
        encoding="ascii",
    )
    subprocess.run([*command, str(source)], check=True)


def test_sequence_length_conversion_checks_only_wider_targets(tmp_path: Path) -> None:
    model = _sequence("SequenceLength")
    model.graph.output[0].CopyFrom(
        helper.make_tensor_value_info("output", TensorProto.INT64, [])
    )
    artifact = compile_onnx(model, tmp_path)
    assert "#if SIZE_MAX > INT64_MAX" in artifact.header_path.read_text()
    assert artifact.load().run(items=[])["output"].item() == 0


@pytest.mark.parametrize("bits32", [False, True])
def test_workspace_includes_target_view_size_and_trailing_padding(
    tmp_path: Path, bits32: bool
) -> None:
    command = _compiler(bits32)
    model = _model(
        [
            helper.make_node("Equal", ["x", "z"], ["mask"]),
            helper.make_node("Where", ["mask", "x", "z"], ["choice"]),
            helper.make_node("Gather", ["choice", "order"], ["y"]),
        ],
        {"x": (TensorProto.STRING, [3]), "z": (TensorProto.STRING, [3])},
        {"y": (TensorProto.STRING, [3])},
        (helper.make_tensor("order", TensorProto.INT64, [3], [2, 0, 1]),),
    )
    result = compile_onnx(model, tmp_path, prefix="typed")
    ws = result.report["workspace"]
    assert ws["payload_bytes"] == 3 * ctypes.sizeof(StringView) + 3
    assert ws["host_alignment"] == ctypes.alignment(StringView)
    assert ws["padding_bytes"] == -ws["payload_bytes"] % ws["host_alignment"]
    assert ws["host_bytes"] == ws["payload_bytes"] + ws["padding_bytes"]
    expected = {
        "ARENA_BYTES": 27 if bits32 else ws["payload_bytes"],
        "WORKSPACE_ALIGNMENT": 4 if bits32 else ws["host_alignment"],
        "WORKSPACE_BYTES": 28 if bits32 else ws["host_bytes"],
        "TOTAL_BYTES": (28 if bits32 else ws["host_bytes"]) + 24,
    }
    source = tmp_path / "workspace.c"
    checks = [
        f"typedef char test_{key}[TYPED_{key} == {value} ? 1 : -1];"
        for key, value in expected.items()
    ]
    source.write_text(
        '#include "typed.h"\n' + "\n".join(checks) + "\n", encoding="ascii"
    )
    subprocess.run([*command, str(source)], check=True)
