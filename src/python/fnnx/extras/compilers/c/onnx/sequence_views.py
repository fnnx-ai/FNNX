"""Plan terminal sequences as fixed lists of spans borrowing caller-owned storage."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace

from onnx import GraphProto, NodeProto, TensorProto, TypeProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import C_TYPES, c_type
from fnnx.extras.compilers.c.onnx.emit import UniqueNames
from fnnx.extras.compilers.c.onnx.folding import outer_scope_names
from fnnx.extras.compilers.c.onnx.loader import normalize_domain
from fnnx.extras.compilers.c.onnx.shapes import static_shape, tensor_types


@dataclass(frozen=True)
class SequenceViewSpec:
    dtype: int
    shape: tuple[int | None, ...] | None
    optional: bool
    parts: int = 0


def _sequence(value: TypeProto, parts: int = 0) -> SequenceViewSpec | None:
    optional = value.HasField("optional_type")
    if optional:
        value = value.optional_type.elem_type
    if not value.HasField("sequence_type"):
        return None
    item = value.sequence_type.elem_type.tensor_type
    if item.elem_type not in C_TYPES:
        raise CompileError("Borrowed sequences require native numeric tensor elements.")
    shape = None
    if item.HasField("shape"):
        shape = tuple(
            dim.dim_value if dim.HasField("dim_value") else None
            for dim in item.shape.dim
        )
        if any(size is not None and size < 0 for size in shape):
            raise CompileError("Invalid negative sequence extent.")
    return SequenceViewSpec(item.elem_type, shape, optional, parts)


def _merge_shapes(
    a: tuple[int | None, ...] | None,
    b: tuple[int | None, ...] | None,
) -> tuple[int | None, ...] | None:
    if a is None:
        return b
    if b is None:
        return a
    if len(a) != len(b) or any(
        x is not None and y is not None and x != y for x, y in zip(a, b, strict=True)
    ):
        raise CompileError("Incompatible sequence item shapes.")
    return tuple(x if x is not None else y for x, y in zip(a, b, strict=True))


def _optional_constructors(graph: GraphProto, opset: int) -> set[str]:
    """Fuse the presence bit of a terminal Optional into its only producer."""
    if opset < 15:
        return set()
    producers = {
        node.output[0]: node
        for node in graph.node
        if not normalize_domain(node.domain)
        and node.op_type == "SequenceConstruct"
        and len(node.output) == 1
    }
    if not producers:
        return set()
    uses = Counter(
        name for n in graph.node for name in (*n.input, *outer_scope_names(n))
    )
    outputs = {o.name for o in graph.output}
    fused: set[str] = set()
    kept = []
    for node in graph.node:
        if (
            node.op_type == "Optional"
            and not normalize_domain(node.domain)
            and len(node.input) == len(node.output) == 1
            and node.input[0] in producers
            and node.output[0] in outputs
            and node.input[0] not in outputs
            and uses[node.input[0]] == 1
            and not uses[node.output[0]]
        ):
            producers[node.input[0]].output[0] = node.output[0]
            fused.add(node.output[0])
        else:
            kept.append(node)
    if fused:
        del graph.node[:]
        graph.node.extend(kept)
    return fused


def _part_bound(node: NodeProto, name: str) -> int:
    if node.op_type == "SequenceConstruct":
        return len(node.input)
    if node.op_type != "If":
        return 1
    index = list(node.output).index(name)
    bound = 1
    for attr in node.attribute:
        branch = attr.g
        if index >= len(branch.output):
            raise CompileError("If branch is missing an output.")
        producers = {output: n for n in branch.node for output in n.output}
        result = branch.output[index].name
        child = producers.get(result)
        if child is not None and child.op_type == "Optional" and child.input:
            result = child.input[0]
            child = producers.get(result)
        if child is not None:
            bound = max(bound, _part_bound(child, result))
    return bound


def _constructed_views(
    graph: GraphProto,
    opset: int,
    fused: set[str],
    terminal: set[str],
    types: dict[str, TypeProto],
) -> dict[str, SequenceViewSpec]:
    stable = {entry.name for entry in (*graph.input, *graph.initializer)}
    views = {}
    for node in graph.node:
        if normalize_domain(node.domain) or node.op_type not in {
            "If",
            "SequenceConstruct",
            "Optional",
        }:
            continue
        for name in terminal.intersection(node.output):
            target = _sequence(types[name])
            if target is None:
                continue
            if node.op_type == "If":
                if opset < (16 if target.optional else 13):
                    raise CompileError("If cannot return sequences at this opset.")
            elif node.op_type == "Optional":
                declared = next(
                    (a.tp for a in node.attribute if a.name == "type"), None
                )
                if (
                    opset < 15
                    or not target.optional
                    or len(node.output) != 1
                    or any(node.input)
                    or declared is None
                ):
                    raise CompileError("Expected a typed empty optional sequence.")
                empty = _sequence(declared)
                if empty is None or empty.dtype != target.dtype or empty.optional:
                    raise CompileError("Empty optional has incompatible sequence type.")
                _merge_shapes(target.shape, empty.shape)
            else:
                if (
                    opset < 11
                    or not node.input
                    or len(node.output) != 1
                    or (name in fused) != target.optional
                ):
                    raise CompileError("Expected a non-empty sequence constructor.")
                for operand in node.input:
                    value = types.get(operand)
                    shape = static_shape(value)
                    if (
                        operand not in stable
                        or value is None
                        or shape is None
                        or value.tensor_type.elem_type != target.dtype
                    ):
                        raise CompileError(
                            "SequenceConstruct requires fixed inputs or initializers."
                        )
                    _merge_shapes(target.shape, shape)
            views[name] = replace(target, parts=_part_bound(node, name))
    return views


def verify_branch_view(outer: SequenceViewSpec, branch: SequenceViewSpec) -> None:
    if (
        outer.dtype != branch.dtype
        or outer.optional != branch.optional
        or branch.parts > outer.parts
    ):
        raise CompileError("If branch has incompatible sequence output.")
    if _merge_shapes(outer.shape, branch.shape) != branch.shape:
        raise CompileError("If branch cannot guarantee the required item shape.")


def borrowed_views(graph: GraphProto, opset: int) -> dict[str, SequenceViewSpec]:
    inputs = {
        entry.name: spec
        for entry in graph.input
        if (spec := _sequence(entry.type)) is not None
    }
    fused = _optional_constructors(graph, opset)
    types = tensor_types(graph)
    outputs = {entry.name for entry in graph.output}
    consumed = {
        name for node in graph.node for name in (*node.input, *outer_scope_names(node))
    }
    if outputs.intersection(inputs):
        raise CompileError("A sequence output aliasing an input requires Identity.")
    views = _constructed_views(graph, opset, fused, outputs - consumed, types)
    views.update(inputs)
    if not inputs:
        return views
    for node in graph.node:
        sources = inputs.keys() & {*node.input, *outer_scope_names(node)}
        if not sources:
            continue
        name = next(iter(sources))
        source = views[name]
        op = node.op_type
        minimum = {
            "Identity": 16 if source.optional else 14,
            "OptionalGetElement": 15 if source.optional else 18,
            "SequenceInsert": 11,
        }
        insert = op == "SequenceInsert"
        if (
            normalize_domain(node.domain)
            or opset < minimum.get(op, opset + 1)
            or len(node.input) not in ((2, 3) if insert else (1,))
            or node.input[0] != name
            or len(sources) != 1
            or len(node.output) != 1
            or node.output[0] not in outputs - consumed
            or (insert and source.optional)
        ):
            raise CompileError(f"Cannot borrow sequence `{name}` for {op}.")
        result = node.output[0]
        target = _sequence(types[result], 3 if insert else 1)
        if (
            target is None
            or target.dtype != source.dtype
            or target.optional != (op == "Identity" and source.optional)
        ):
            raise CompileError(f"Incompatible sequence output `{result}`.")
        if insert:
            item = types.get(node.input[1])
            shape = static_shape(item)
            stable = {entry.name for entry in (*graph.input, *graph.initializer)}
            if (
                item is None
                or shape is None
                or item.tensor_type.elem_type != source.dtype
                or node.input[1] not in stable
            ):
                raise CompileError(
                    "SequenceInsert requires a fixed input or initializer."
                )
            _merge_shapes(target.shape, shape)
            if len(node.input) == 3 and node.input[2]:
                index = types.get(node.input[2])
                if (
                    index is None
                    or index.tensor_type.elem_type
                    not in (TensorProto.INT32, TensorProto.INT64)
                    or static_shape(index) not in ((), (1,))
                ):
                    raise CompileError(
                        "SequenceInsert requires a scalar integer position."
                    )
        merged = _merge_shapes(source.shape, target.shape)
        views[name] = replace(source, shape=merged)
        views[result] = target
    return views


def sequence_guard(symbol: str, spec: SequenceViewSpec) -> str:
    tests = []
    if spec.shape is not None:
        tests.append(f"item->rank != {len(spec.shape)}u")
        tests.extend(
            f"item->shape[{axis}] != {size}u"
            for axis, size in enumerate(spec.shape)
            if size is not None
        )
    fixed = f"if ({' || '.join(tests)}) return 1;" if tests else ""
    return f"""static int {symbol}(const fnnx_sequence_view* view)
{{
    size_t i;
    if (!view) return {int(not spec.optional)};
    if ((view->count && !view->items) || view->count > SIZE_MAX / sizeof(*view->items)) return 1;
    for (i = 0; i < view->count; ++i) {{
        const fnnx_tensor_view* item = view->items + i;
        size_t k, bytes = sizeof({c_type(spec.dtype)});
        if ((item->rank && !item->shape) || item->rank > SIZE_MAX / sizeof(*item->shape)) return 1;
        {fixed}
        for (k = 0; k < item->rank; ++k) {{
            if (item->shape[k] < 0 || (uint64_t)item->shape[k] > SIZE_MAX) return 1;
            if (item->shape[k] && bytes > SIZE_MAX / (size_t)item->shape[k]) return 1;
            bytes *= (size_t)item->shape[k];
        }}
        if (bytes && !item->data) return 1;
    }}
    return 0;
}}"""


def transfer_sequence(
    source: str, target: str, require_present: bool, status: str
) -> tuple[str, ...]:
    checks = [f"if (!{target}) return {status};"]
    if require_present:
        checks.append(f"if (!{source}) return {status};")
    return (
        *checks,
        f"if ({source}) {{",
        f"    {target}->items = {source}->items;",
        f"    {target}->count = {source}->count;",
        f"    {target}->present = 1;",
        "} else {",
        f"    {target}->present = 0;",
        "}",
    )


def insert_sequence(
    source: str,
    target: str,
    tensor: str,
    rank: int,
    dims: str,
    position: str | None,
    status: str,
    names: UniqueNames,
) -> tuple[str, ...]:
    offset = names.assign("offset", fallback="offset")
    lines = [
        "{",
        f"    if (!{target}) return {status};",
        f"    size_t {offset} = {source}->count;",
    ]
    if position:
        index = names.assign("position", fallback="position")
        magnitude = names.assign("magnitude", fallback="magnitude")
        lines.extend(
            (
                f"    int64_t {index} = {position}[0];",
                f"    uint64_t {magnitude} = {index} < 0 ? 0u - (uint64_t){index} : (uint64_t){index};",
                f"    if ({magnitude} > {offset}) return {status};",
                f"    {offset} = {index} < 0 ? {offset} - (size_t){magnitude} : (size_t){magnitude};",
            )
        )
    lines.extend(
        (
            f"    {target}[0].items = {source}->items;",
            f"    {target}[0].count = {offset};",
            f"    {target}[1].items = NULL;",
            f"    {target}[1].count = 1;",
            f"    {target}[1].repeat.data = {tensor};",
            f"    {target}[1].repeat.shape = {dims};",
            f"    {target}[1].repeat.rank = {rank}u;",
            f"    {target}[2].items = {source}->items ? {source}->items + {offset} : NULL;",
            f"    {target}[2].count = {source}->count - {offset};",
            f"    {target}[0].present = {target}[1].present = {target}[2].present = 1;",
            "}",
        )
    )
    return tuple(lines)
