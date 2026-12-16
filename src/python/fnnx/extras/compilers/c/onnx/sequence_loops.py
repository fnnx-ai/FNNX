"""Plan loops whose only recurrent state is append-only tensor sequences."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from onnx import GraphProto, NodeProto, TensorProto, TypeProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import C_TYPES
from fnnx.extras.compilers.c.onnx.folding import free_names, outer_scope_names
from fnnx.extras.compilers.c.onnx.loader import normalize_domain
from fnnx.extras.compilers.c.onnx.loop_slices import (
    Index,
    constant_index,
    derive_index,
    slice_window,
)
from fnnx.extras.compilers.c.onnx.sequence_views import (
    MapAction,
    SequenceViewSpec,
    _merge_shapes,
    _sequence,
    _tensor_item,
    bind_map_result,
)
from fnnx.extras.compilers.c.onnx.shapes import static_shape, tensor_types


@dataclass(frozen=True)
class SequenceLoop:
    sources: tuple[str, ...]
    prefixes: tuple[str | None, ...]
    literals: dict[str, TensorProto]


@dataclass(frozen=True)
class _State:
    index: int
    appended: MapAction | None = None


def _scalar(value: TypeProto | None, dtype: int) -> bool:
    return (
        value is not None
        and value.tensor_type.elem_type == dtype
        and static_shape(value) == ()
    )


def _is_sequence_loop(node: NodeProto) -> bool:
    if normalize_domain(node.domain) or node.op_type != "Loop":
        return False
    return any(
        item.type.HasField("sequence_type") or item.type.HasField("optional_type")
        for a in node.attribute
        for item in a.g.input[2:]
    )


def mapped_inputs(graph: GraphProto) -> set[str]:
    mapped = set()
    fixed = {entry.name for entry in graph.output}
    for node in graph.node:
        if not normalize_domain(node.domain) and node.op_type == "SequenceMap":
            mapped.update(node.input)
        elif _is_sequence_loop(node):
            mapped.update(outer_scope_names(node))
            fixed.update(node.input)
        else:
            fixed.update(node.input)
            fixed.update(outer_scope_names(node))
    return mapped - fixed


@dataclass
class _Analysis:
    types: dict[str, TypeProto]
    views: dict[str, SequenceViewSpec]
    dynamic: set[str]
    sources: list[str] = field(default_factory=list)
    items: dict[str, MapAction] = field(default_factory=dict)
    states: dict[str, _State] = field(default_factory=dict)
    indices: dict[str, Index] = field(default_factory=dict)
    constants: dict[str, TensorProto] = field(default_factory=dict)
    literals: dict[str, TensorProto] = field(default_factory=dict)
    conditions: set[str] = field(default_factory=set)
    sequences: dict[str, str] = field(default_factory=dict)
    inner: dict[str, TypeProto] = field(default_factory=dict)

    def source(self, name: str) -> MapAction:
        if name not in self.sources:
            self.sources.append(name)
        return MapAction("Identity", (self.sources.index(name),))

    def capture(self, name: str) -> None:
        if name in self.views and not self.views[name].singleton:
            if self.views[name].optional or self.views[name].parts:
                raise CompileError("Loop requires a stable sequence capture.")
            self.sequences[name] = name
        elif name in self.dynamic and name in self.types:
            self.views[name] = replace(_tensor_item(self.types[name]), singleton=True)
            self.items[name] = self.source(name)
        else:
            raise CompileError(f"Unsupported Loop capture `{name}`.")

    def constant(self, name: str, tensor: TensorProto) -> None:
        if tensor.data_type not in C_TYPES or any(size < 0 for size in tensor.dims):
            raise CompileError("Loop constant requires a native tensor.")
        self.constants[name] = tensor
        index = constant_index(tensor)
        if index:
            self.indices[name] = index

    def item(self, name: str) -> MapAction | None:
        if name in self.items:
            return self.items[name]
        if name not in self.constants:
            return None
        tensor = self.constants[name]
        key = f"@literal/{name}"
        while key in self.types or key in self.views:
            key += "_"
        self.views[key] = SequenceViewSpec(
            tensor.data_type, tuple(tensor.dims), False, singleton=True
        )
        self.literals[key] = tensor
        action = self.source(key)
        self.items[name] = action
        return action

    def step(self, node: NodeProto) -> None:
        op = node.op_type
        if (
            normalize_domain(node.domain)
            or len(node.output) != 1
            or (node.attribute and op != "Constant")
        ):
            raise CompileError(f"Unsupported append loop operation `{op}`.")
        args = node.input
        name = node.output[0]
        if op == "Constant":
            if (
                args
                or len(node.attribute) != 1
                or node.attribute[0].name != "value"
                or not node.attribute[0].HasField("t")
            ):
                raise CompileError("Loop constants require a tensor value.")
            self.constant(name, node.attribute[0].t)
            return
        index = derive_index(node, self.indices)
        if index:
            self.indices[name] = index
            return
        if op == "Identity" and len(args) == 1:
            source = args[0]
            if source in self.constants:
                self.constant(name, self.constants[source])
            elif source in self.indices:
                self.indices[name] = self.indices[source]
            elif source in self.conditions:
                self.conditions.add(name)
            elif source in self.items:
                self.items[name] = self.items[source]
            elif source in self.states:
                self.states[name] = self.states[source]
            elif source in self.sequences:
                self.sequences[name] = self.sequences[source]
            else:
                raise CompileError(f"Unknown loop value `{source}`.")
        elif (
            op == "SequenceAt"
            and len(args) == 2
            and args[0] in self.sequences
            and self.indices.get(args[1]) == Index()
        ):
            original = self.sequences[args[0]]
            self.items[name] = self.source(original)
            if name in self.inner:
                item = _tensor_item(self.inner[name])
                source_view = self.views[original]
                if source_view.dtype != item.dtype:
                    raise CompileError("SequenceAt has inconsistent item type.")
                self.views[original] = replace(
                    source_view, shape=_merge_shapes(source_view.shape, item.shape)
                )
        elif op == "Slice":
            window = slice_window(node, self.indices)
            value = self.item(args[0])
            if value is None or value.op != "Identity":
                raise CompileError("Loop Slice requires a stable input.")
            self.items[name] = MapAction("Slice", value.operands, window)
        elif (op == "Shape" and len(args) == 1) or (
            op in {"Add", "Sub", "Mul", "Div"} and len(args) == 2
        ):
            if any(
                self.item(key) is None or self.items[key].op != "Identity"
                for key in args
            ):
                raise CompileError(
                    "Loop item expression needs a materialized intermediate."
                )
            self.items[name] = MapAction(
                op, tuple(self.items[key].operands[0] for key in args)
            )
        elif op == "SequenceInsert" and (
            len(args) == 2 or (len(args) == 3 and not args[2])
        ):
            state = self.states.get(args[0])
            appended = self.item(args[1])
            if not state or state.appended or not appended:
                raise CompileError(
                    "Loop must append one independent item per iteration."
                )
            self.states[name] = replace(state, appended=appended)
        else:
            raise CompileError(f"Unsupported append loop operation `{op}`.")

    def analyze(
        self, node: NodeProto, empty: set[str], inputs: set[str], terminal: set[str]
    ) -> SequenceLoop:
        if (
            len(node.attribute) != 1
            or node.attribute[0].name != "body"
            or len(node.input) != len(node.output) + 2
            or not node.output
            or not set(node.output) <= terminal
        ):
            raise CompileError("Expected terminal Loop sequence states.")
        body = node.attribute[0].g
        if (
            len(body.input) != len(node.input)
            or len(body.output) != len(node.output) + 1
            or body.sparse_initializer
            or not _scalar(self.types.get(node.input[0]), TensorProto.INT64)
            or (
                node.input[1]
                and not _scalar(self.types.get(node.input[1]), TensorProto.BOOL)
            )
            or not _scalar(body.input[0].type, TensorProto.INT64)
            or not _scalar(body.input[1].type, TensorProto.BOOL)
            or not _scalar(body.output[0].type, TensorProto.BOOL)
        ):
            raise CompileError(
                "Sequence Loop requires a finite scalar count and a boolean condition."
            )
        self.inner = tensor_types(body)
        self.indices[body.input[0].name] = Index()
        for tensor in body.initializer:
            self.constant(tensor.name, tensor)
        self.conditions.add(body.input[1].name)
        for i, entry in enumerate(body.input[2:]):
            self.states[entry.name] = _State(i)
        for name in sorted(free_names(body)):
            if name not in inputs:
                raise CompileError(
                    "Sequence Loop captures require caller-owned inputs."
                )
            self.capture(name)
        for step in body.node:
            self.step(step)
        if body.output[0].name not in self.conditions:
            raise CompileError(
                "An append loop cannot change its continuation condition."
            )
        prefixes = []
        for i, name in enumerate(node.output):
            state = self.states.get(body.output[i + 1].name)
            initial = node.input[i + 2]
            if (
                not state
                or state.index != i
                or not state.appended
                or initial not in self.views
                or initial not in inputs | empty
            ):
                raise CompileError(
                    "Loop state must preserve its own prefix and append one item."
                )
            start = self.views[initial]
            dest = _sequence(self.types[name], 1)
            if (
                dest is None
                or dest.optional
                or start.optional
                or start.singleton
                or dest.dtype != start.dtype
            ):
                raise CompileError("Loop state requires matching tensor sequences.")
            shape = dest.shape
            for entry in (body.input[i + 2], body.output[i + 1]):
                spec = _sequence(entry.type)
                if spec is None or spec.optional or spec.dtype != dest.dtype:
                    raise CompileError("Loop state changes its item type.")
                shape = _merge_shapes(shape, spec.shape)
            prefix = None if initial in empty else initial
            if prefix:
                self.views[prefix] = replace(
                    start, shape=_merge_shapes(start.shape, shape)
                )
            target = replace(
                dest,
                shape=shape,
                parts=2 if prefix and state.appended.op == "Identity" else 1,
            )
            operands = tuple(self.sources[k] for k in state.appended.operands)
            self.views[name] = bind_map_result(
                target, state.appended, operands, self.views
            )
            prefixes.append(prefix)
        return SequenceLoop(tuple(self.sources), tuple(prefixes), self.literals)


def plan_sequence_loops(
    graph: GraphProto,
    opset: int,
    views: dict[str, SequenceViewSpec],
    declared: GraphProto,
) -> dict[str, SequenceLoop]:
    if not any(node.op_type in {"Loop", "SequenceEmpty"} for node in graph.node):
        return {}
    types = tensor_types(graph)
    # Inference can copy the initial sequence's item shape to a Loop result,
    # even when later iterations append items of a different rank.
    for entry in declared.output:
        if entry.type.HasField("sequence_type"):
            types[entry.name] = entry.type
    inputs = {entry.name for entry in graph.input}
    outputs = {entry.name for entry in graph.output}
    consumed = {
        name for node in graph.node for name in (*node.input, *outer_scope_names(node))
    }
    eligible = mapped_inputs(graph)
    empty = set()
    loops = {}
    for node in graph.node:
        if (
            not normalize_domain(node.domain)
            and node.op_type == "SequenceEmpty"
            and opset >= 11
        ):
            if node.input or len(node.output) != 1:
                raise CompileError("Invalid SequenceEmpty arity.")
            name = node.output[0]
            spec = _sequence(types[name], 1) if name in types else None
            dtype = next(
                (a.i for a in node.attribute if a.name == "dtype"), TensorProto.FLOAT
            )
            if spec is None or spec.dtype != dtype or spec.optional:
                raise CompileError("SequenceEmpty requires matching tensor elements.")
            empty.add(name)
            views[name] = spec
            continue
        uses = views.keys() & {*node.input, *outer_scope_names(node)}
        if not _is_sequence_loop(node):
            if uses & empty or (node.op_type == "Loop" and uses):
                raise CompileError("Invalid use of a sequence inside a loop.")
            continue
        if opset < 13:
            raise CompileError("Loop requires opset 13 for sequence states.")
        analyzer = _Analysis(types, views, eligible)
        loop = analyzer.analyze(node, empty, inputs, outputs - consumed)
        loops[node.output[0]] = loop
    return loops
