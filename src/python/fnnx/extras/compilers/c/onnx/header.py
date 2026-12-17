"""Rendering a planned program as one self-contained, STB-style C99 header."""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from onnx import TensorProto
from onnx.numpy_helper import to_array

from fnnx import __version__
from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.codegen import (
    IOTensor,
    LabelTable,
    NodeEntry,
    Program,
    StaticBuffer,
)
from fnnx.extras.compilers.c.onnx.dtypes import (
    STORAGE_TYPES,
    c_type,
    element_size,
    numpy_dtype_name,
)
from fnnx.extras.compilers.c.onnx.emit import (
    INVALID_ARGUMENT_STATUS,
    comment_safe,
    initializer_lines,
    scalar_literal,
    string_literal,
)
from fnnx.extras.compilers.c.onnx.loader import display_domain
from fnnx.extras.compilers.c.onnx.memory import bind_workspace


def render_header(program: Program) -> str:
    """The complete `<prefix>.h` text: declarations, then a guarded implementation."""
    program = bind_workspace(program)
    upper = program.prefix.upper()
    lines: list[str] = [
        *_preamble(program),
        f"#ifndef {upper}_H_INCLUDED",
        f"#define {upper}_H_INCLUDED",
        "",
        "#include <stdint.h>",
        "#include <stddef.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        *_rng_declarations(program),
        *_map_declarations(program),
        *_string_declarations(program),
        *_string_buffer_declarations(program),
        *_sequence_declarations(program),
        *_status_enum(program),
        *_footprint_macros(program),
        *_runtime_dim_macros(program),
        *_io_macros(program),
        *_label_declarations(program),
        *_entry_declarations(program),
        "#ifdef __cplusplus",
        "}",
        "#endif",
        "",
        f"#endif /* {upper}_H_INCLUDED */",
        "",
        f"#ifdef {upper}_IMPLEMENTATION",
        f"#ifndef {upper}_IMPLEMENTATION_INCLUDED",
        f"#define {upper}_IMPLEMENTATION_INCLUDED",
        "",
        "#include <math.h>",
        "#include <string.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        *_label_definitions(program),
        *_weight_definitions(program),
        *_kernel_definitions(program),
        *_entry_definitions(program),
        "#ifdef __cplusplus",
        "}",
        "#endif",
        "",
        f"#endif /* {upper}_IMPLEMENTATION_INCLUDED */",
        f"#endif /* {upper}_IMPLEMENTATION */",
    ]
    return "\n".join(lines) + "\n"


def _map_declarations(program: Program) -> list[str]:
    if not any(t.map_key is not None for t in program.inputs):
        return []
    return [
        "#ifndef FNNX_MAP_VIEW_DEFINED",
        "#define FNNX_MAP_VIEW_DEFINED",
        "/* Borrowed parallel arrays of count keys and values. Keys must be unique.",
        " * Keep string storage alive while reading any returned string views. */",
        "typedef struct { const void* keys; const void* values; size_t count; } fnnx_map_view;",
        "#endif",
        "",
    ]


def _rng_declarations(program: Program) -> list[str]:
    if not program.requires_rng:
        return []
    return [
        "#ifndef FNNX_RNG_DEFINED",
        "#define FNNX_RNG_DEFINED",
        "/* Supply independent uniform draws in [0, 1). The caller owns the stream.",
        " * seed points to the ONNX seed during this call only, or is NULL if absent.",
        " * index starts at zero for each invocation of a sampling operator.",
        " * The callback chooses the generator and how to initialize seeded streams. */",
        "typedef struct {",
        "    void* state;",
        "    double (*uniform)(void* state, const float* seed, size_t index);",
        "} fnnx_rng;",
        "#endif",
        "",
    ]


def _sequence_declarations(program: Program) -> list[str]:
    if not any(t.view for t in (*program.inputs, *program.outputs)):
        return []
    return [
        "#ifndef FNNX_SEQUENCE_VIEW_DEFINED",
        "#define FNNX_SEQUENCE_VIEW_DEFINED",
        "typedef struct { const void* data; const int64_t* shape; size_t rank; } fnnx_tensor_view;",
        "typedef struct { const fnnx_tensor_view* items; size_t count; } fnnx_sequence_view;",
        "/* Output parts borrow input storage. Keep the data and descriptors alive.",
        " * Read each part in order. A non-null items pointer gives count contiguous",
        " * descriptors, otherwise repeat the provided tensor count times.",
        " * An absent optional has present == 0 on its first part. */",
        "typedef struct {",
        "    const fnnx_tensor_view* items;",
        "    size_t count;",
        "    fnnx_tensor_view repeat;",
        "    int present;",
        "} fnnx_sequence_part;",
        "#endif",
        "#ifndef FNNX_SEQUENCE_BUFFER_DEFINED",
        "#define FNNX_SEQUENCE_BUFFER_DEFINED",
        "/* Zero all fields to query count, dims and elements. Then supply",
        " * items[count], shapes[dims] and data[elements] of the output dtype",
        " * with capacities in their respective units, and run again. */",
        "typedef struct {",
        "    fnnx_tensor_view* items;",
        "    int64_t* shapes;",
        "    void* data;",
        "    size_t item_capacity, shape_capacity, element_capacity;",
        "    size_t count, dims, elements;",
        "} fnnx_sequence_buffer;",
        "#endif",
        "",
    ]


def _string_declarations(program: Program) -> list[str]:
    buffers: tuple[IOTensor | StaticBuffer, ...] = (
        *program.inputs,
        *program.outputs,
        *program.weights,
        *program.scratch,
    )
    if not (
        any(t.map_key == TensorProto.STRING for t in program.inputs)
        or any(t.elem_type == TensorProto.STRING for t in buffers)
        or any(
            t.elem_type == TensorProto.STRING
            for node in program.nodes
            for t in (*node.inputs, *node.outputs)
        )
    ):
        return []
    return [
        *(
            ["/* StringNormalizer accepts ASCII inputs only. */"]
            if any(f.name.endswith("_stringnormalizer") for f in program.functions)
            else []
        ),
        "#ifndef FNNX_STRING_VIEW_ABI_V1",
        "#define FNNX_STRING_VIEW_ABI_V1",
        "/* Borrowed UTF-8 bytes, including embedded NUL. Empty views may use NULL.",
        "   Output views can reference input bytes. Keep those alive while consuming results. */",
        "typedef struct { const unsigned char* data; size_t length; } fnnx_string_view;",
        "#endif",
        "",
    ]


def _string_buffer_declarations(program: Program) -> list[str]:
    if not any(t.string_buffer for t in program.outputs):
        return []
    return [
        "#ifndef FNNX_STRING_BUFFER_ABI_V1",
        "#define FNNX_STRING_BUFFER_ABI_V1",
        "typedef struct { unsigned char* data; size_t capacity; size_t required; } fnnx_string_buffer;",
        "static inline int fnnx_string_bytes_bound(const fnnx_string_view* x, size_t count, size_t* bytes)",
        "{",
        "    size_t i, total = 0;",
        "    if (!bytes || (!x && count)) return 1;",
        "    for (i = 0; i < count; ++i) {",
        "        if (x[i].length > SIZE_MAX - total) return 1;",
        "        total += x[i].length;",
        "    }",
        "    *bytes = total;",
        "    return 0;",
        "}",
        "#endif",
        "/* Pass one buffer per case-changing output.",
        "   Query all exact byte counts together using {NULL, 0, 0} in each buffer.",
        "   This sets required without writing outputs. Output and length pointers may be NULL.",
        "   To run directly, fnnx_string_bytes_bound sums a source's input lengths.",
        "   Supply disjoint writable data (non-NULL even at zero bytes) and capacity.",
        "   Output views borrow this storage. Keep it alive while consuming results. */",
        "",
    ]


def _payload_bytes(buffer: StaticBuffer) -> int:
    if buffer.elem_type != TensorProto.STRING or buffer.tensor is None:
        return 0
    return sum(len(payload) for payload in buffer.tensor.string_data)


def buffer_bytes(buffers: Iterable[StaticBuffer]) -> int:
    return sum(
        buffer.declared_count * element_size(buffer.elem_type) + _payload_bytes(buffer)
        for buffer in buffers
    )


def _footprint_value(
    buffers: tuple[StaticBuffer, ...], program: Program | None = None
) -> str:
    views = sum(b.declared_count for b in buffers if b.elem_type == TensorProto.STRING)
    size = buffer_bytes(buffers)
    if not views and not (
        program and (program.default_item_count or program.index_tables)
    ):
        return str(size)
    parts = [str(size - views * element_size(TensorProto.STRING))]
    if views:
        parts.append(f"{views} * sizeof(fnnx_string_view)")
    if program:
        if program.default_item_count:
            parts.append(f"{program.default_item_count} * sizeof(fnnx_tensor_view)")
        parts.extend(
            f"{count} * sizeof({dtype})"
            for dtype, count in program.index_counts.items()
        )
    return "(" + " + ".join(parts) + ")"


def _preamble(program: Program) -> list[str]:
    variable = any(t.length_name or t.view for t in program.outputs)
    upper = program.prefix.upper()
    opsets = ", ".join(
        f"{display_domain(domain)}={version}"
        for domain, version in sorted(program.opsets.items())
    )
    bindings = (
        ", ".join(
            f"{name}={value}" for name, value in sorted(program.dim_bindings.items())
        )
        or "none"
    )
    weights = buffer_bytes(program.weights)
    arena = buffer_bytes(program.scratch)
    per_node = (
        [f" * `{program.prefix}_node_<id>_run` runs one node on the caller's buffers."]
        if program.nodes
        else []
    )
    return [
        "/*",
        f" * {program.prefix}.h - generated by FNNX {__version__} "
        "(fnnx.extras.compilers.c)",
        f" * from {comment_safe(program.source)}.",
        " *",
        " * Self-contained C99 inference code: no dynamic allocation, no I/O, "
        + ("every buffer" if program.runtime_dims or variable else "every shape"),
        " * "
        + ("sized" if program.runtime_dims or variable else "fixed")
        + " at compile time, and libm the only thing to link against. Builds clean",
        " * under -std=c99 -Wall -Wextra -Werror -Werror=vla.",
        " *",
        " * Usage: include this header wherever the declarations are needed, and in exactly",
        " * one translation unit ask for the implementation as well:",
        " *",
        f" *     #define {upper}_IMPLEMENTATION",
        f' *     #include "{program.prefix}.h"',
        " *",
        f" * `{program.prefix}_run` runs the whole model, returning {upper}_OK on success.",
        *per_node,
        " * Every buffer is caller-provided, contiguous and row-major, of exactly the shape",
        f" * the {upper}_* macros below describe.",
        *_runtime_dim_preamble(program),
        *(
            [
                " * For variable outputs, DIM and COUNT give capacities. Trailing size_t pointers",
                " * receive actual extents along LENGTH_AXIS, in output order. Results occupy",
                " * a packed row-major prefix, including when the returned length is zero.",
            ]
            if any(t.length_axis is not None for t in program.outputs)
            else []
        ),
        " *",
        f" * Pass a non-null `{program.prefix}_workspace_t*` last. No initialization is needed.",
        " * Reuse it for sequential calls. Concurrent calls need separate workspaces",
        " * and disjoint writable buffers. Keep workspace storage separate from all I/O.",
        f" * {upper}_WORKSPACE_BYTES includes alignment padding and any reserved byte.",
        " *",
        *(
            [
                " * The payload includes target-sized tables. See the footprint macros below."
            ]
            if program.default_item_count or program.index_tables
            else [
                " * The payload includes string views. See the target-sized footprint macros."
            ]
            if any(
                b.elem_type == TensorProto.STRING
                for b in (*program.scratch, *program.weights)
            )
            else [
                f" * Buffer payload: {weights + arena} bytes ({weights} of weights, {arena} in workspace)"
            ]
        ),
        f" * Opset imports: {opsets}",
        f" * Dimension bindings: {bindings}",
        *_runtime_dim_summary(program),
        " */",
    ]


def _runtime_dim_preamble(program: Program) -> list[str]:
    if not program.runtime_dims:
        return []
    upper = program.prefix.upper()
    listed = ", ".join(f"`{dim.c_name}`" for dim in program.runtime_dims)
    return [
        " *",
        f" * Runtime dimensions: every entrypoint takes {listed} ahead of its buffers, as",
        f" * the sizes this call works at. Each must lie in [1, {upper}_DIM_*_MAX]; outside",
        f" * that the call returns {upper}_{INVALID_ARGUMENT_STATUS} and writes nothing.",
        " * Buffers are sized for the maxima, but a call reads and writes only the leading",
        " * elements of the shape its dimension values give — the shape below is the",
        " * capacity, not what any one call passes.",
    ]


def _runtime_dim_summary(program: Program) -> list[str]:
    if not program.runtime_dims:
        return []
    listed = ", ".join(f"{dim.name}<={dim.maximum}" for dim in program.runtime_dims)
    return [f" * Runtime dimensions: {listed}"]


def _status_enum(program: Program) -> list[str]:
    upper = program.prefix.upper()
    return [
        "/* Status codes returned by the entrypoints. */",
        f"typedef enum {program.prefix}_status {{",
        f"    {upper}_OK = 0,",
        f"    {upper}_{INVALID_ARGUMENT_STATUS} = 1",
        f"}} {program.prefix}_status;",
        "",
    ]


def _footprint_macros(program: Program) -> list[str]:
    upper = program.prefix.upper()
    # Offsets and row-major strides are in elements. The whole target array,
    # including byte counts for copies, must be addressable by size_t.
    largest: dict[int, int] = {}
    for buffer in program.scratch:
        count = buffer.declared_count
        if count >= 2**64:
            raise CompileError("Scratch array exceeds the C99 64-bit index range.")
        largest[buffer.elem_type] = max(largest.get(buffer.elem_type, 0), count)
    checks = [
        f"typedef char {upper}_arena_{dtype}_fits_size_t["
        f"{count}u <= SIZE_MAX / sizeof({c_type(dtype)}) ? 1 : -1];"
        for dtype, count in largest.items()
    ]
    return [
        "/* Buffer payload in bytes. ARENA is inside the workspace. STATIC excludes padding and the empty-workspace byte. */",
        f"#define {upper}_WEIGHTS_BYTES {_footprint_value(program.weights, program)}",
        f"#define {upper}_ARENA_BYTES {_footprint_value(program.scratch)}",
        f"#define {upper}_STATIC_BYTES {_footprint_value(program.weights + program.scratch, program)}",
        *checks,
        "",
        *_workspace_declaration(program),
    ]


def _runtime_dim_macros(program: Program) -> list[str]:
    lines: list[str] = []
    for dim in program.runtime_dims:
        lines.append(
            f"/* Runtime dimension `{comment_safe(dim.name)}`: the largest value the "
            f"`{dim.c_name}` parameter may take. */"
        )
        lines.append(f"#define {dim.macro(program.prefix)} {dim.maximum}")
        lines.append("")
    return lines


def _io_macros(program: Program) -> list[str]:
    lines = _tensor_macros(program.inputs, program.outputs, owner="")
    for node in program.nodes:
        lines.extend(
            _tensor_macros(node.inputs, node.outputs, owner=f" of node `{node.id}`")
        )
    return lines


def _tensor_macros(
    inputs: Iterable[IOTensor], outputs: Iterable[IOTensor], *, owner: str
) -> list[str]:
    lines: list[str] = []
    inputs = tuple(inputs)
    for role, tensors in (("Input", inputs), ("Output", outputs)):
        for tensor in tensors:
            lines.append(
                f"/* {role} `{comment_safe(tensor.name)}`{comment_safe(owner)}: "
                f"{_tensor_label(tensor)}. */"
            )
            lines.append(f"#define {tensor.macro}_RANK {len(tensor.shape)}")
            lines.extend(
                f"#define {tensor.macro}_DIM_{axis} {size}"
                for axis, size in enumerate(tensor.shape)
            )
            lines.append(
                f"#define {tensor.macro}_COUNT {tensor.elem_count * tensor.string_parts}"
            )
            if (
                tensor.map_key is not None
                or tensor.view
                or tensor.elem_type == TensorProto.STRING
            ):
                lines.append(
                    f"#define {tensor.macro}_BYTES ({tensor.macro}_COUNT * sizeof({tensor.storage_type}))"
                )
            # Host size_t may be wider than the target's. Reject impossible buffers
            # before C pointer arithmetic or a memcpy byte count could wrap.
            if tensor.elem_count:
                lines.append(
                    f"typedef char {tensor.macro}_fits_size_t["
                    f"{tensor.macro}_COUNT <= SIZE_MAX / sizeof({tensor.storage_type}) ? 1 : -1];"
                )
            if tensor.string_buffer:
                source = next(
                    t for t in inputs if t.name == tensor.string_buffer_source
                )
                lines.append(
                    f"/* {tensor.string_buffer} capacity bound: sum of byte lengths in {source.c_name}. */"
                )
            if tensor.string_parts > 1:
                lines.append(
                    "/* COUNT gives the view count. Each logical string uses consecutive views. */"
                )
                lines.append(
                    f"#define {tensor.macro}_STRING_PARTS {tensor.string_parts}"
                )
            if tensor.nullable:
                lines.append(
                    f"#define {tensor.macro}_NULLABLE 1 /* NULL means absent. */"
                )
            if tensor.sequence_axis is not None:
                lines.extend(
                    [
                        "/* Packed sequence in item order. The size_t array receives",
                        " * the item count followed by each item width on SEQUENCE_AXIS. */",
                        f"#define {tensor.macro}_SEQUENCE_AXIS {tensor.sequence_axis}",
                        f"#define {tensor.macro}_KEEPDIMS {int(tensor.sequence_keepdims)}",
                        f"#define {tensor.macro}_LENGTH_COUNT {tensor.length_count}",
                        f"typedef char {tensor.macro}_lengths_fit_size_t["
                        f"{tensor.macro}_LENGTH_COUNT <= SIZE_MAX / sizeof(size_t) ? 1 : -1];",
                    ]
                )
            if tensor.length_axis is not None:
                lines.append(f"#define {tensor.macro}_LENGTH_AXIS {tensor.length_axis}")
                lines.append(
                    f"#define {tensor.macro}_LENGTH_MAX {tensor.shape[tensor.length_axis]}"
                )
                if not tensor.elem_count and tensor.shape[tensor.length_axis]:
                    # Zero-width rows have a length but no byte-count check.
                    lines.append(
                        f"typedef char {tensor.macro}_length_fits_size_t["
                        f"{tensor.macro}_LENGTH_MAX <= SIZE_MAX ? 1 : -1];"
                    )
            lines.append("")
    return lines


def _tensor_label(tensor: IOTensor) -> str:
    """The tensor's type, with any axis that scales named after the dimension it scales with."""
    if tensor.map_key is not None:
        return f"map with {c_type(tensor.map_key)} keys and {c_type(tensor.elem_type)} values"
    if tensor.view:
        dims = tensor.view.shape
        shape = (
            "?"
            if dims is None
            else ", ".join("?" if x is None else str(x) for x in dims)
        )
        if tensor.view.singleton:
            return f"one {numpy_dtype_name(tensor.elem_type)}[{shape}] tensor in a sequence view of count 1"
        prefix = "optional " if tensor.view.optional else ""
        return f"{prefix}sequence of {numpy_dtype_name(tensor.elem_type)}[{shape}]"
    if not tensor.runtime_shape:
        return _type_label(tensor.elem_type, tensor.shape)
    axes = [
        str(term.size)
        if term.dim is None
        else (term.dim if term.coefficient == 1 else f"{term.coefficient}*{term.dim}")
        for term in tensor.runtime_shape
    ]
    return (
        f"{numpy_dtype_name(tensor.elem_type)}[{', '.join(axes)}], "
        f"at most {_type_label(tensor.elem_type, tensor.shape)}"
    )


def _label_declarations(program: Program) -> list[str]:
    """The class-label tables, declared: metadata for the caller, not data any kernel reads.

    They carry external linkage rather than being `static` like the buffers below: they are
    part of what the artifact publishes, and a `static` array no emitted statement names
    would fail the header's own `-Wall -Werror` build contract.
    """
    lines: list[str] = []
    for table in program.labels:
        lines.append(
            f"/* Class labels of output `{comment_safe(table.tensor)}`, "
            f"one per element of its trailing axis. */"
        )
        lines.append(f"#define {table.macro} {len(table.values)}")
        lines.append(
            f"extern const {_label_c_type(table.elem_type)} "
            f"{table.symbol}[{table.macro}];"
        )
        lines.append("")
    return lines


def _label_definitions(program: Program) -> list[str]:
    lines: list[str] = []
    for table in program.labels:
        lines.append(
            f"const {_label_c_type(table.elem_type)} {table.symbol}[{table.macro}] = {{"
        )
        lines.extend(initializer_lines(_label_literals(table)))
        lines.append("};")
        lines.append("")
    return lines


def _label_literals(table: LabelTable) -> list[str]:
    if table.elem_type == TensorProto.STRING:
        return [string_literal(str(value)) for value in table.values]
    return [scalar_literal(value, table.elem_type) for value in table.values]


def _label_c_type(elem_type: int) -> str:
    return "char* const" if elem_type == TensorProto.STRING else c_type(elem_type)


def _entry_declarations(program: Program) -> list[str]:
    lines = [
        "/* Runs the whole model. Returns one of the status codes above. */",
        f"int {program.prefix}_run({_signature(program, program)});",
        "",
    ]
    for node in program.nodes:
        lines.append(
            f"/* Runs node `{comment_safe(node.id)}` on buffers of the caller's own. */"
        )
        lines.append(f"int {node.symbol}({_signature(program, node)});")
        lines.append("")
    return lines


def _entry_definitions(program: Program) -> list[str]:
    lines: list[str] = []
    # Node entrypoints first: the whole-model one calls them, and a reader follows the
    # header top to bottom.
    for node in program.nodes:
        lines.extend(_entry_definition(program, node.symbol, node))
    lines.extend(_entry_definition(program, f"{program.prefix}_run", program))
    return lines


def _entry_definition(
    program: Program, symbol: str, entry: Program | NodeEntry
) -> list[str]:
    inputs, outputs, body = entry.inputs, entry.outputs, entry.body
    lines = [f"int {symbol}({_signature(program, entry)})", "{"]
    storage = [t.string_buffer for t in outputs if t.string_buffer]
    status = f"{program.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
    lines.append(f"    if (workspace == NULL) return {status};")
    if entry.requires_rng:
        lines.append(f"    if (!rng || !rng->uniform) return {status};")
    if storage:
        first = storage[0]
        for i, name in enumerate(storage):
            lines.append(
                f"    if (!{name} || (!{name}->data && {name}->capacity)) return {status};"
            )
            if i:
                lines.append(
                    f"    if ((!{name}->data) != (!{first}->data)) return {status};"
                )
            for previous in storage[:i]:
                lines.append(
                    f"    if ({name} == {previous} || ({name}->data && {name}->data == {previous}->data)) return {status};"
                )
        for tensor in outputs:
            if tensor.elem_count:
                lines.append(
                    f"    if ({first}->data && !{tensor.c_name}) return {status};"
                )
    for tensor in outputs:
        if tensor.length_name:
            condition = f"{storage[0]}->data && " if storage else ""
            lines.append(
                f"    if ({condition}{tensor.length_name} == NULL) return {status};"
            )
    for statement in (*_dim_guard(program), *_string_guards(program, inputs), *body):
        lines.extend(f"    {line}" if line else "" for line in statement.splitlines())
    lines.append(f"    return {program.prefix.upper()}_OK;")
    lines.append("}")
    lines.append("")
    return lines


def _string_guards(program: Program, inputs: tuple[IOTensor, ...]) -> list[str]:
    dims = {d.name: d.c_name for d in program.runtime_dims}
    status = f"{program.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
    checks = []
    for tensor in inputs:
        if (
            tensor.map_key is not None
            or tensor.elem_type != TensorProto.STRING
            or tensor.elem_count == 0
        ):
            continue
        name = tensor.c_name
        variable = "i" if name != "i" else "j"
        count = f"{tensor.elem_count}u"
        if tensor.runtime_shape:
            count = " * ".join(
                f"{term.size}u"
                if term.dim is None
                else f"{term.coefficient}u * (size_t){dims[term.dim]}"
                for term in tensor.runtime_shape
            )
        view = f"{name}[{variable}]"
        checks.append(
            f"if ({name} == NULL) return {status};\n"
            f"for (size_t {variable} = 0; {variable} < {count}; ++{variable}) {{\n"
            f"    if ({view}.length && !{view}.data) return {status};\n"
            "}"
        )
    return checks


def _dim_guard(program: Program) -> list[str]:
    """Refuse a dimension value outside the range the artifact was compiled for.

    First thing in every entrypoint, before a single buffer is written: a rejected call
    leaves the caller's outputs exactly as it found them.
    """
    if not program.runtime_dims:
        return []
    tests = " || ".join(
        f"{dim.c_name} < 1 || {dim.c_name} > {dim.macro(program.prefix)}"
        for dim in program.runtime_dims
    )
    status = f"{program.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
    return [f"if ({tests}) {{\n    return {status};\n}}"]


def _signature(program: Program, entry: Program | NodeEntry) -> str:
    inputs, outputs = entry.inputs, entry.outputs
    parameters = [f"int32_t {dim.c_name}" for dim in program.runtime_dims]
    parameters += [f"const {tensor.storage_type}* {tensor.c_name}" for tensor in inputs]
    parameters += [f"{tensor.storage_type}* {tensor.c_name}" for tensor in outputs]
    parameters += [
        f"size_t* {tensor.length_name}" for tensor in outputs if tensor.length_name
    ]
    parameters += [
        f"fnnx_string_buffer* {tensor.string_buffer}"
        for tensor in outputs
        if tensor.string_buffer
    ]
    if entry.requires_rng:
        parameters.append("const fnnx_rng* rng")
    parameters.append(f"{program.prefix}_workspace_t* workspace")
    return ", ".join(parameters)


def _weight_definitions(program: Program) -> list[str]:
    lines: list[str] = []
    for table in program.index_tables:
        lines.append(
            f"static const {table.c_type} {table.symbol}[{len(table.values)}] = {{"
        )
        lines.extend(initializer_lines(table.values))
        lines.extend(("};", ""))
    for buffer in program.weights:
        literals = list(_literals(buffer))
        if not literals:
            literals = ["0"]
        lines.append(_buffer_comment("Initializer", buffer))
        lines.append(
            f"static const {c_type(buffer.elem_type)} "
            f"{buffer.symbol}[{buffer.declared_count}] = {{"
        )
        lines.extend(initializer_lines(literals))
        lines.append("};")
        lines.append("")
    return lines


def workspace_fields(program: Program) -> list[StaticBuffer]:
    # Group wide elements first to limit padding, with host-independent ordering.
    return sorted(
        program.scratch,
        key=lambda b: (
            16 if b.elem_type == TensorProto.STRING else element_size(b.elem_type)
        ),
        reverse=True,
    )


def _workspace_declaration(program: Program) -> list[str]:
    prefix = program.prefix
    upper = prefix.upper()
    lines = [
        "/* Caller-owned scratch for one in-flight invocation. */",
        "typedef struct {",
    ]
    if not program.scratch:
        lines.append("    unsigned char reserved;")
    for buffer in workspace_fields(program):
        lines.append(f"    {_buffer_comment('Intermediate', buffer)}")
        lines.append(
            f"    {c_type(buffer.elem_type)} {buffer.symbol}[{buffer.declared_count}];"
        )
    lines.extend(
        [
            f"}} {prefix}_workspace_t;",
            f"#define {upper}_WORKSPACE_BYTES sizeof({prefix}_workspace_t)",
            f"struct {prefix}_workspace_probe {{ unsigned char pad; {prefix}_workspace_t value; }};",
            f"#define {upper}_WORKSPACE_ALIGNMENT offsetof(struct {prefix}_workspace_probe, value)",
            f"#define {upper}_TOTAL_BYTES ({upper}_WEIGHTS_BYTES + {upper}_WORKSPACE_BYTES)",
            "",
        ]
    )
    return lines


def _kernel_definitions(program: Program) -> list[str]:
    lines: list[str] = []
    for function in program.functions:
        lines.extend(function.definition.splitlines())
        lines.append("")
    return lines


def _literals(buffer: StaticBuffer) -> Iterator[str]:
    assert buffer.tensor is not None
    if buffer.elem_type == TensorProto.STRING:
        if len(buffer.tensor.string_data) != buffer.elem_count:
            raise CompileError(
                f"String initializer `{buffer.name}` has the wrong length."
            )
        return (_string_view_literal(payload) for payload in buffer.tensor.string_data)
    values = to_array(buffer.tensor).reshape(-1)
    if buffer.elem_type in STORAGE_TYPES:
        bits = values.view(f"u{values.itemsize}")
        return (f"{int(value)}u" for value in bits)
    return (scalar_literal(value, buffer.elem_type) for value in values.tolist())


def _string_view_literal(payload: bytes) -> str:
    if not payload:
        return "{NULL, 0}"
    try:
        payload.decode("utf-8")
    except UnicodeError as exc:
        raise CompileError("String initializer contains invalid UTF-8.") from exc
    data = "\n".join(
        initializer_lines((str(byte) for byte in payload), indent="        ")
    )
    return f"{{(const unsigned char[]){{\n{data}\n    }}, {len(payload)}u}}"


def _buffer_comment(role: str, buffer: StaticBuffer) -> str:
    note = (
        " (zero-element; C99 forbids a zero-length array)"
        if buffer.elem_count == 0
        else ""
    )
    return (
        f"/* {role} `{comment_safe(buffer.name)}`: "
        f"{_type_label(buffer.elem_type, buffer.shape)}{note}. */"
    )


def _type_label(elem_type: int, shape: tuple[int, ...]) -> str:
    return f"{numpy_dtype_name(elem_type)}[{', '.join(str(size) for size in shape)}]"
