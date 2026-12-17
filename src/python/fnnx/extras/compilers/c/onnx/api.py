"""The standalone ONNX-to-C entrypoint and the compile report it writes."""

from __future__ import annotations

import ctypes
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from onnx import ModelProto, TensorProto

from fnnx import __version__
from fnnx.extras.compilers.c.map_view import MapView
from fnnx.extras.compilers.c.onnx.codegen import IOTensor, Program, build_program
from fnnx.extras.compilers.c.onnx.dtypes import c_type, element_size, numpy_dtype_name
from fnnx.extras.compilers.c.onnx.frontend import prepare_model
from fnnx.extras.compilers.c.onnx.header import (
    buffer_bytes,
    render_header,
    workspace_fields,
)
from fnnx.extras.compilers.c.onnx.loader import display_domain, load_model
from fnnx.extras.compilers.c.onnx.memory import (
    forward_state_copies,
    plan_memory,
    share_index_tables,
)
from fnnx.extras.compilers.c.onnx.plan_check import verify_plan
from fnnx.extras.compilers.c.onnx.runtime_dims import ShapeTerm, resolve_runtime_dims
from fnnx.extras.compilers.c.onnx.scan_time import direct_scan
from fnnx.extras.compilers.c.onnx.specialize import specialize
from fnnx.extras.compilers.c.result import CompileResult
from fnnx.extras.compilers.c.sequence_view import (
    SequenceBuffer,
    SequencePart,
    SequenceView,
    TensorView,
)

from fnnx.extras.compilers.c.string_view import StringView

COMPILER = "fnnx.extras.compilers.c"


def compile_onnx(
    source: str | os.PathLike[str] | ModelProto,
    output_dir: str | os.PathLike[str],
    *,
    dim_bindings: Mapping[str, int] | None = None,
    runtime_dims: Mapping[str, int] | None = None,
    prefix: str | None = None,
) -> CompileResult:
    """Compile an ONNX model into a single self-contained C99 header plus a report.

    `source` is a path to a `.onnx` file or an in-memory `ModelProto`. `prefix` defaults to
    the graph name, sanitized to a C identifier. `runtime_dims` maps a symbolic dimension to
    the largest size the artifact must serve, leaving the actual size to each call; every
    other symbolic dimension is fixed at compile time. Compilation is all-or-nothing:
    nothing is written unless the whole model compiles.
    """
    loaded = load_model(source)
    dims = resolve_runtime_dims(
        runtime_dims,
        dim_bindings,
        prefix=prefix if prefix is not None else loaded.model.graph.name,
    )

    def build(bindings: Mapping[str, int]) -> Program:
        prepared = prepare_model(loaded, dim_bindings=bindings)
        program = build_program(prepared, prefix=prefix, runtime_dims=dims)
        if dims:
            return program
        forwarded = forward_state_copies(prepared.model.graph, program)
        # Removing a live interval can change the planner's greedy placement.
        if forwarded is not program and buffer_bytes(
            plan_memory(forwarded).scratch
        ) < buffer_bytes(plan_memory(program).scratch):
            return forwarded
        return program

    bindings = dim_bindings or {}
    program = direct_scan(loaded, dims, prefix=prefix, dim_bindings=bindings)
    if program is None:
        program = (
            specialize(build, dims, dim_bindings=bindings) if dims else build(bindings)
        )
    return write_artifact(
        program,
        output_dir,
        options={
            "prefix": prefix,
            "dim_bindings": dict(sorted((dim_bindings or {}).items())),
            "runtime_dims": dict((runtime_dims or {}).items()),
        },
    )


def write_artifact(
    program: Program, output_dir: str | os.PathLike[str], *, options: dict[str, Any]
) -> CompileResult:
    """Render `program` into its output directory, creating the directory if needed.

    The last step of every compilation, and the only one that writes: a model that fails to
    compile leaves no partial artifact behind.
    """
    planned = plan_memory(program)
    verification = verify_plan(program, planned)
    planned = share_index_tables(planned)
    report = build_report(planned, options=options)
    report["memory_verification"] = verification
    original_bytes = buffer_bytes(program.scratch)
    report["memory_plan"] = {
        "original_arena_bytes": original_bytes,
        "saved_bytes": original_bytes - report["memory"]["arena_bytes"],
        "original_buffers": len(program.scratch),
        "planned_buffers": len(planned.scratch),
    }
    header = render_header(planned)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    header_path = directory / report["header"]
    report_path = directory / f"{program.prefix}_report.json"
    header_path.write_text(header, encoding="utf-8")
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return CompileResult(
        header_path=header_path, report_path=report_path, report=report
    )


def build_report(program: Program, *, options: dict[str, Any]) -> dict[str, Any]:
    """Machine-readable description of the artifact, for tooling and for the harness."""
    counts = program.index_counts
    index_bytes = counts.get("size_t", 0) * ctypes.sizeof(ctypes.c_size_t) + counts.get(
        "ptrdiff_t", 0
    ) * ctypes.sizeof(ctypes.c_ssize_t)
    weights_bytes = (
        buffer_bytes(program.weights)
        + program.default_item_count * ctypes.sizeof(TensorView)
        + index_bytes
    )
    arena_bytes = buffer_bytes(program.scratch)
    string_views = {
        role: sum(
            b.declared_count for b in buffers if b.elem_type == TensorProto.STRING
        )
        for role, buffers in (("weights", program.weights), ("arena", program.scratch))
    }
    memory: dict[str, Any] = {
        "weights_bytes": weights_bytes,
        "arena_bytes": arena_bytes,
        "static_bytes": weights_bytes + arena_bytes,
    }
    if counts:
        memory["index_tables"] = {
            "tables": len(program.index_tables),
            "entries": counts,
            "host_bytes": index_bytes,
        }
    if program.default_item_count:
        memory["sequence_defaults"] = {
            "items": program.default_item_count,
            "host_item_bytes": ctypes.sizeof(TensorView),
        }
    if any(string_views.values()):
        memory["string_views"] = {
            **string_views,
            "host_view_bytes": element_size(TensorProto.STRING),
        }
    return {
        "fnnx_version": __version__,
        "compiler": COMPILER,
        "prefix": program.prefix,
        "header": f"{program.prefix}.h",
        "graph": program.graph_name,
        "options": options,
        "dim_bindings": dict(sorted(program.dim_bindings.items())),
        "runtime_dims": [
            {
                "name": dim.name,
                "max": dim.maximum,
                "parameter": dim.c_name,
                "macro": dim.macro(program.prefix),
            }
            for dim in program.runtime_dims
        ],
        "opsets": {
            display_domain(domain): version
            for domain, version in sorted(program.opsets.items())
        },
        "kernels": [function.name for function in program.functions],
        "class_labels": [
            {
                "tensor": table.tensor,
                "symbol": table.symbol,
                "macro": table.macro,
                "dtype": "str" if table.elem_type == TensorProto.STRING else "int64",
                "values": list(table.values),
            }
            for table in program.labels
        ],
        "memory": memory,
        "workspace": _workspace_report(program, weights_bytes, arena_bytes),
        "entrypoint": {
            "symbol": f"{program.prefix}_run",
            **({"requires_rng": True} if program.requires_rng else {}),
            "inputs": [_tensor_report(tensor) for tensor in program.inputs],
            "outputs": [_tensor_report(tensor) for tensor in program.outputs],
        },
        "nodes": [
            {
                "id": node.id,
                "symbol": node.symbol,
                **({"requires_rng": True} if node.requires_rng else {}),
                "inputs": [_tensor_report(tensor) for tensor in node.inputs],
                "outputs": [_tensor_report(tensor) for tensor in node.outputs],
            }
            for node in program.nodes
        ],
    }


def _workspace_report(program: Program, weights: int, payload: int) -> dict[str, Any]:
    """Estimate the host layout without allocating an array for a large model."""
    reserved = int(not program.scratch)
    offset = reserved
    alignment = 1
    for field in workspace_fields(program):
        dtype = c_type(field.elem_type)
        native = (
            StringView
            if dtype == "fnnx_string_view"
            else getattr(ctypes, "c_" + dtype.removesuffix("_t"))
        )
        step = ctypes.alignment(native)
        alignment = max(alignment, step)
        offset += -offset % step + field.declared_count * ctypes.sizeof(native)
    size = offset + -offset % alignment
    upper = program.prefix.upper()
    return {
        "c_type": f"{program.prefix}_workspace_t",
        "parameter": "workspace",
        "bytes_macro": f"{upper}_WORKSPACE_BYTES",
        "alignment_macro": f"{upper}_WORKSPACE_ALIGNMENT",
        "host_bytes": size,
        "host_alignment": alignment,
        "host_total_bytes": weights + size,
        "payload_bytes": payload,
        "padding_bytes": size - payload - reserved,
        "reserved_bytes": reserved,
        "mutable_static_bytes": 0,
    }


def _tensor_report(tensor: IOTensor) -> dict[str, Any]:
    """One tensor of an entrypoint's signature; `shape` is the buffer's capacity.

    With runtime dimensions in play the buffer is sized for their maxima while a call works
    at whatever sizes it passes, so `runtime_shape` says how each axis follows from them —
    which is what the load-and-run harness sizes its arrays by.
    """
    report = {
        "name": tensor.name,
        "c_name": tensor.c_name,
        "macro": tensor.macro,
        "dtype": numpy_dtype_name(tensor.elem_type),
        "c_type": tensor.storage_type,
        "shape": list(tensor.shape),
        "elem_count": tensor.elem_count,
        "bytes": tensor.elem_count
        * tensor.string_parts
        * element_size(tensor.elem_type),
    }
    if tensor.map_key is not None:
        report.update(
            bytes=ctypes.sizeof(MapView),
            map_key=numpy_dtype_name(tensor.map_key),
            map_key_c_type=c_type(tensor.map_key),
            map_value_c_type=c_type(tensor.elem_type),
            bytes_macro=f"{tensor.macro}_BYTES",
        )
        return report
    if tensor.view or tensor.elem_type == TensorProto.STRING:
        report["bytes_macro"] = f"{tensor.macro}_BYTES"
    if tensor.view:
        parts = tensor.view.parts
        report.update(
            bytes=ctypes.sizeof(SequencePart) * parts
            if parts
            else ctypes.sizeof(SequenceView),
            sequence_parts=parts,
            item_shape=tensor.view.shape,
            optional_sequence=tensor.view.optional,
        )
        if tensor.view.singleton:
            report["sequence_singleton"] = True
        if tensor.view.needs_storage:
            report.update(
                bytes=ctypes.sizeof(SequenceBuffer),
                sequence_buffer=True,
            )
    if tensor.nullable:
        report["nullable"] = True
    if tensor.sequence_axis is not None:
        report["sequence_axis"] = tensor.sequence_axis
        report["sequence_keepdims"] = tensor.sequence_keepdims
        report["length_parameter"] = tensor.length_name
        report["length_count"] = tensor.length_count
    if tensor.elem_type == TensorProto.STRING:
        report["string_parts"] = tensor.string_parts
        report["view_count"] = tensor.elem_count * tensor.string_parts
    if tensor.string_buffer:
        report["string_buffer_parameter"] = tensor.string_buffer
        report["string_bytes_bound_input"] = tensor.string_buffer_source
        report["string_encoding"] = "ascii"
    if tensor.length_axis is not None:
        report["length_axis"] = tensor.length_axis
        report["length_parameter"] = tensor.length_name
    if tensor.runtime_shape:
        report["runtime_shape"] = [_axis_report(term) for term in tensor.runtime_shape]
    return report


def _axis_report(term: ShapeTerm) -> Any:
    if term.dim is None:
        return term.size
    return {"dim": term.dim, "coefficient": term.coefficient}
