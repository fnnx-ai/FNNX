"""Planning a prepared graph into C: buffers, kernel dispatch, and the entrypoint body."""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from onnx import GraphProto, NodeProto, TensorProto, TypeProto, helper

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import c_type, element_size, element_type_name
from fnnx.extras.compilers.c.onnx.emit import (
    INVALID_ARGUMENT_STATUS,
    UniqueNames,
    reserve_workspace,
    sanitize_identifier,
)
from fnnx.extras.compilers.c.onnx.folding import free_names, outer_scope_names
from fnnx.extras.compilers.c.onnx.frontend import PreparedModel
from fnnx.extras.compilers.c.onnx.functions import (
    MAX_EXPANSION_DEPTH,
    Expansion,
    expand_subgraph,
    expand_function,
)
from fnnx.extras.compilers.c.onnx.kernels import (
    KERNELS,
    CFunction,
    ConstantData,
    KernelGenerator,
    NodeContext,
    ScratchBuffer,
    TensorRef,
)
from fnnx.extras.compilers.c.onnx.loader import display_domain, normalize_domain
from fnnx.extras.compilers.c.onnx.loop import plan_loop
from fnnx.extras.compilers.c.onnx.map_kernels import map_kernel
from fnnx.extras.compilers.c.onnx.registry import KernelSpec
from fnnx.extras.compilers.c.onnx.runtime_dims import RuntimeDim, ShapeTerm
from fnnx.extras.compilers.c.onnx.scan import plan_scan
from fnnx.extras.compilers.c.onnx.sequence_views import (
    SequenceViewSpec,
    insert_sequence,
    sequence_guard,
    transfer_sequence,
    verify_branch_view,
)
from fnnx.extras.compilers.c.onnx.shapes import graph_label, static_shape, tensor_types

DEFAULT_PREFIX = "fnnx_model"


@dataclass(frozen=True)
class IOTensor:
    """A tensor the caller provides a buffer for: a graph input or output.

    `shape` is the buffer's capacity — the extents at the runtime dimensions' maxima — and
    `runtime_shape`, present only where the artifact has runtime dimensions, says which of
    those extents scale with which dimension.
    """

    name: str
    c_name: str
    macro: str
    elem_type: int
    shape: tuple[int, ...]
    runtime_shape: tuple[ShapeTerm, ...] = ()
    owner: str = ""
    length_axis: int | None = None
    length_name: str | None = None
    nullable: bool = False
    sequence_axis: int | None = None
    sequence_keepdims: bool = True
    sequence_count: int | None = None
    string_parts: int = 1
    string_buffer: str | None = None
    string_buffer_source: str | None = None
    view: SequenceViewSpec | None = None
    map_key: int | None = None

    @property
    def length_count(self) -> int:
        if self.sequence_count is not None:
            return self.sequence_count + 1
        if self.sequence_axis is not None:
            return self.shape[self.sequence_axis] + 1
        return int(self.length_axis is not None)

    @property
    def storage_type(self) -> str:
        if self.map_key is not None:
            return "fnnx_map_view"
        if self.view is None:
            return c_type(self.elem_type)
        if self.view.needs_storage:
            return "fnnx_sequence_buffer"
        return "fnnx_sequence_part" if self.view.parts else "fnnx_sequence_view"

    @property
    def elem_count(self) -> int:
        return math.prod(self.shape)


@dataclass(frozen=True)
class StaticBuffer:
    """A fixed-size array for an embedded weight or a workspace field."""

    name: str
    symbol: str
    elem_type: int
    shape: tuple[int, ...]
    tensor: TensorProto | None
    call_local: bool = False

    @property
    def elem_count(self) -> int:
        return math.prod(self.shape)

    @property
    def declared_count(self) -> int:
        """C99 has no zero-length arrays, yet a zero-element tensor still needs an address."""
        return max(1, self.elem_count)


@dataclass(frozen=True)
class IndexTable:
    symbol: str
    c_type: str
    values: tuple[str, ...]


@dataclass(frozen=True)
class LabelTable:
    """Class names the header publishes alongside the output tensor they describe."""

    tensor: str
    symbol: str
    macro: str
    elem_type: int
    values: tuple[str, ...] | tuple[int, ...]


@dataclass(frozen=True)
class NodeEntry:
    """A per-node entrypoint the artifact publishes beside the whole-model one.

    `id` is the FNNX op-instance id the caller knows the node by; `symbol` is what that id
    was sanitized to, which is what the header actually declares.
    """

    id: str
    symbol: str
    inputs: tuple[IOTensor, ...]
    outputs: tuple[IOTensor, ...]
    body: tuple[str, ...]
    body_owners: tuple[str, ...] = ()
    requires_rng: bool = False


@dataclass(frozen=True)
class ArtifactScope:
    """What a graph shares with the other graphs compiled into the same header.

    `prefix` is the artifact-wide prefix kernels, their scratch and their constant tables
    are named from, so that graphs using the same kernel share one definition; `symbols`
    hands out every other identifier, keeping the graphs' own definitions distinct.
    """

    prefix: str
    symbols: UniqueNames


@dataclass(frozen=True)
class PinnedRange:
    """A call or loop whose boundaries must retain the enclosing buffers."""

    begin: int
    end: int
    symbols: tuple[str, ...]


@dataclass(frozen=True)
class Program:
    """Everything the header renderer needs, with every ordering already fixed.

    `body_owners` names, per statement, the node the statement was emitted for; it is what
    lets a failure to compile a whole family of shapes point back at a node of the model.
    """

    prefix: str
    graph_name: str
    source: str
    opsets: dict[str, int]
    dim_bindings: dict[str, int]
    inputs: tuple[IOTensor, ...]
    outputs: tuple[IOTensor, ...]
    weights: tuple[StaticBuffer, ...]
    scratch: tuple[StaticBuffer, ...]
    functions: tuple[CFunction, ...]
    body: tuple[str, ...]
    labels: tuple[LabelTable, ...] = ()
    nodes: tuple[NodeEntry, ...] = ()
    runtime_dims: tuple[RuntimeDim, ...] = ()
    body_owners: tuple[str, ...] = ()
    buffer_uses: tuple[tuple[str, ...], ...] = ()
    default_item_count: int = 0
    index_tables: tuple[IndexTable, ...] = ()
    inplace_pairs: tuple[tuple[str, str], ...] = ()
    pins: tuple[PinnedRange, ...] = ()
    storage_aliases: tuple[tuple[str, str], ...] = ()
    requires_rng: bool = False

    @property
    def index_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for table in self.index_tables:
            counts[table.c_type] = counts.get(table.c_type, 0) + len(table.values)
        return counts


def build_program(
    prepared: PreparedModel,
    *,
    prefix: str | None = None,
    scope: ArtifactScope | None = None,
    runtime_dims: tuple[RuntimeDim, ...] = (),
    scan_time: RuntimeDim | None = None,
) -> Program:
    """Plan the C code for a prepared graph.

    `prefix` defaults to the graph name, sanitized to a C identifier, and to `fnnx_model`
    when that leaves nothing. `scope` compiles this graph as one of several sharing a
    header — kernels deduplicated between them, identifiers kept apart — and defaults to a
    scope of the graph's own; a caller passing one owns reserving `runtime_dims`' parameter
    names in it, so that no tensor is emitted under a name a parameter already carries.
    """
    return _ProgramBuilder(prepared, prefix, scope, runtime_dims, scan_time).build()


def reserve_entry_parameters(
    scope: ArtifactScope, runtime_dims: Sequence[RuntimeDim]
) -> None:
    """Reserve shared ABI names before assigning tensor and pipeline identifiers."""
    names = scope.symbols
    reserve_workspace(names, scope.prefix)
    for dim in runtime_dims:
        taken = names.assign(dim.c_name, fallback=dim.c_name)
        if taken != dim.c_name:
            raise CompileError(
                f"Runtime dimension `{dim.name}` collides with the workspace ABI. Choose a different prefix."
            )


@dataclass
class _Slot:
    """Where a tensor's data lives, as a C expression, plus its static type."""

    expr: str
    elem_type: int
    shape: tuple[int, ...]
    private_weight: bool = False


def _slot_for(ref: TensorRef) -> _Slot:
    return _Slot(ref.expr, ref.elem_type, ref.shape)


def _initializers(graph: GraphProto) -> dict[str, TensorProto]:
    return {initializer.name: initializer for initializer in graph.initializer}


def _bound(ref: TensorRef | None) -> TensorRef:
    """An operand an expansion binds; it only ever binds ones the node actually passes."""
    if ref is None:
        raise CompileError("the function body binds an operand the node does not pass.")
    return ref


def _string_parts(graph: GraphProto, types: dict[str, TypeProto]) -> dict[str, int]:
    """One view per leaf, independent of how many UTF-8 bytes that leaf carries."""
    parts: dict[str, int] = {}
    for node in graph.node:
        if normalize_domain(node.domain) == "" and node.op_type == "StringConcat":
            if len(node.input) != 2 or len(node.output) != 1:
                raise CompileError("StringConcat requires two inputs and one output.")
            name = node.output[0]
            count = sum(parts.get(key, 1) for key in node.input)
            shape = static_shape(types.get(name))
            if shape is None or count * max(
                1, math.prod(shape)
            ) > sys.maxsize // element_size(TensorProto.STRING):
                raise CompileError(
                    f"StringConcat cannot size the view buffer for `{name}`."
                )
            parts[name] = count
        elif parts and any(
            key in parts for key in (*node.input, *outer_scope_names(node))
        ):
            raise CompileError(f"`{node.op_type}` cannot consume segmented strings.")
    return parts


@dataclass
class _ProgramBuilder:
    prepared: PreparedModel
    requested_prefix: str | None
    requested_scope: ArtifactScope | None = None
    runtime_dims: tuple[RuntimeDim, ...] = ()
    scan_time: RuntimeDim | None = None

    prefix: str = field(init=False)
    scope: ArtifactScope = field(init=False)
    types: dict[str, TypeProto] = field(init=False)
    constants: dict[str, TensorProto] = field(init=False)
    string_parts: dict[str, int] = field(init=False)
    buffer_sources: dict[str, str] = field(default_factory=dict, init=False)
    string_buffers: dict[str, tuple[str, str]] = field(default_factory=dict, init=False)
    shape_tables: dict[tuple[int, ...], str] = field(default_factory=dict, init=False)
    default_item_count: int = field(default=0, init=False)
    prechecks: list[str] = field(default_factory=list, init=False)
    lengths: dict[str, str] = field(default_factory=dict, init=False)
    slots: dict[str, _Slot] = field(default_factory=dict, init=False)
    local_buffers: set[str] = field(default_factory=set, init=False)
    depth: int = field(default=0, init=False)
    referenced: set[str] = field(default_factory=set, init=False)
    weights: list[StaticBuffer] = field(default_factory=list, init=False)
    scratch: list[StaticBuffer] = field(default_factory=list, init=False)
    kernel_scratch: dict[str, StaticBuffer] = field(default_factory=dict, init=False)
    constants_data: dict[str, TensorProto] = field(default_factory=dict, init=False)
    functions: dict[str, CFunction] = field(default_factory=dict, init=False)
    statements: list[str] = field(default_factory=list, init=False)
    statement_owners: list[str] = field(default_factory=list, init=False)
    buffer_uses: list[tuple[str, ...]] = field(default_factory=list, init=False)
    inplace_pairs: list[tuple[str, str]] = field(default_factory=list, init=False)
    pins: list[PinnedRange] = field(default_factory=list, init=False)
    requires_rng: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        graph = self.prepared.model.graph
        source = (
            self.requested_prefix if self.requested_prefix is not None else graph.name
        )
        self.prefix = sanitize_identifier(source, fallback=DEFAULT_PREFIX)
        if self.requested_scope is not None:
            self.scope = self.requested_scope
        else:
            self.scope = ArtifactScope(self.prefix, UniqueNames())
            reserve_entry_parameters(self.scope, self.runtime_dims)
        self.types = tensor_types(graph)
        self.constants = _initializers(graph)
        self.string_parts = _string_parts(graph, self.types)

    @property
    def graph(self) -> GraphProto:
        return self.prepared.model.graph

    @property
    def names(self) -> UniqueNames:
        """One namespace for parameters and static buffers alike, across every graph.

        A parameter that happened to match a buffer symbol would shadow it inside the
        entrypoint; a buffer two graphs of one artifact both named would be defined twice.
        """
        return self.scope.symbols

    def _emit(self, statements: Iterable[str], owner: str) -> None:
        for statement in statements:
            self.statements.append(statement)
            self.statement_owners.append(owner)

    def build(self) -> Program:
        if (self.prepared.sequences or self.prepared.views) and (
            self.requested_scope is not None or self.runtime_dims
        ):
            raise CompileError(
                "Sequence outputs require a standalone fixed-shape entrypoint."
            )
        if self.requested_scope is not None and self.prepared.output_axes:
            producer = next(
                node
                for node in self.graph.node
                if any(name in self.prepared.output_axes for name in node.output)
            )
            raise CompileError(
                f"Node `{producer.name}` (`{producer.op_type}`): pipeline connections "
                "require fixed output lengths."
            )
        self._plan_string_buffers()
        inputs = self._plan_inputs()
        self._check_extents()
        self._plan_weights()
        outputs, copies = self._plan_outputs()
        labels = self._plan_labels(outputs)
        for node in self.graph.node:
            self._emit_node(node)
        self._emit(copies, "")
        unused = [
            f"(void){tensor.c_name};"
            for tensor in (*inputs, *outputs)
            if tensor.c_name not in self.referenced
        ]
        prologue = unused
        if self.string_buffers:
            storage = self.string_buffers.values()
            prologue.extend(f"size_t {required};" for _, required in storage)
            prologue.extend(self.prechecks)
            prologue.extend(
                f"{param}->required = {required};" for param, required in storage
            )
            first, _ = next(iter(storage))
            prologue.append(f"if (!{first}->data) return {self.prefix.upper()}_OK;")
        return Program(
            prefix=self.prefix,
            graph_name=self.graph.name,
            source=f"ONNX graph `{self.graph.name}`",
            opsets=dict(self.prepared.opsets),
            dim_bindings=dict(self.prepared.dim_bindings),
            inputs=inputs,
            outputs=outputs,
            # A buffer no emitted statement names — a weight nothing reads, or the
            # intermediate of a zero-element copy that compiles to nothing — would be a
            # `static` the C compiler warns about, so only the referenced ones are emitted.
            weights=tuple(
                weight for weight in self.weights if weight.symbol in self.referenced
            ),
            scratch=tuple(
                buffer for buffer in self.scratch if buffer.symbol in self.referenced
            ),
            functions=tuple(self.functions.values()),
            body=tuple(prologue + self.statements),
            labels=labels,
            runtime_dims=self.runtime_dims,
            body_owners=tuple([""] * len(prologue) + self.statement_owners),
            buffer_uses=tuple(self.buffer_uses),
            inplace_pairs=tuple(self.inplace_pairs),
            pins=tuple(self.pins),
            default_item_count=self.default_item_count,
            requires_rng=self.requires_rng,
        )

    def _plan_string_buffers(self) -> None:
        # The size query must be executable before any model output is touched.
        for node in self.graph.node:
            if normalize_domain(node.domain) or node.op_type != "StringNormalizer":
                continue
            action = next(
                (a.s for a in node.attribute if a.name == "case_change_action"), b"NONE"
            )
            if action == b"NONE":
                continue
            if action not in (b"UPPER", b"LOWER"):
                raise CompileError(
                    f"Node `{node.name}`: invalid StringNormalizer case_change_action."
                )
            if (
                self.requested_scope is not None
                or len(node.input) != 1
                or len(node.output) != 1
                or node.input[0] not in {v.name for v in self.graph.input}
                or node.output[0] not in {v.name for v in self.graph.output}
                or any(
                    node.output[0] in (*n.input, *outer_scope_names(n))
                    for n in self.graph.node
                )
            ):
                raise CompileError(
                    f"Node `{node.name}`: StringNormalizer case changes require a direct "
                    "graph input and a terminal graph output."
                )
            self.buffer_sources[node.output[0]] = node.input[0]

    def _plan_labels(self, outputs: tuple[IOTensor, ...]) -> tuple[LabelTable, ...]:
        """Give every class-label table a symbol and a macro, keyed to its output tensor."""
        by_name = {tensor.name: tensor for tensor in outputs}
        tables = []
        for labels in self.prepared.class_labels:
            tensor = by_name.get(labels.tensor)
            if tensor is None:
                raise CompileError(
                    f"Graph `{graph_label(self.graph)}`: the class labels of "
                    f"`{labels.tensor}` describe a tensor the graph does not output."
                )
            symbol = self.names.assign(
                f"{self.prefix}_classlabels_{tensor.c_name}",
                fallback=f"{self.prefix}_classlabels",
            )
            tables.append(
                LabelTable(
                    tensor=tensor.name,
                    symbol=symbol,
                    # Derived from the symbol rather than from the output's own macro family,
                    # because the symbol is the name `self.names` has already made unique:
                    # two tables keying one tensor would otherwise share a macro and define
                    # it twice with the two lengths.
                    macro=f"{symbol.upper()}_COUNT",
                    elem_type=labels.elem_type,
                    values=labels.values,
                )
            )
        return tuple(tables)

    def _plan_inputs(self) -> tuple[IOTensor, ...]:
        inputs = []
        for entry in self.graph.input:
            if (
                entry.type.HasField("optional_type")
                and self.requested_scope is not None
            ):
                raise CompileError(
                    "Pipeline connections require non-optional tensor inputs."
                )
            elem_type, shape = self._tensor_type(entry.name, f"input `{entry.name}`")
            c_name = self.names.assign(entry.name, fallback="input")
            self.slots[entry.name] = _Slot(c_name, elem_type, shape)
            view = self.prepared.views.get(entry.name)
            if view:
                symbol = self._storage_symbol("check", entry.name)
                self.functions[symbol] = CFunction(symbol, sequence_guard(symbol, view))
                status = f"{self.scope.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
                self.referenced.add(c_name)
                self._emit((f"if ({symbol}({c_name})) return {status};",), entry.name)
            inputs.append(
                self._io_tensor(entry.name, c_name, "INPUT", elem_type, shape)
            )
        return tuple(inputs)

    def _check_extents(self) -> None:
        for name, expected in self.prepared.input_checks.items():
            slot = self.slots[name]
            if all(value is None for value in expected):
                continue
            self._mark_used(slot)
            self.buffer_uses.append((slot.expr,))
            status = f"{self.scope.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
            comparisons = " || ".join(
                f"{slot.expr}[{i}] != {value}"
                for i, value in enumerate(expected)
                if value is not None
            )
            self._emit((f"if ({comparisons}) {{\n    return {status};\n}}",), name)

        for name, total in self.prepared.split_totals.items():
            slot = self.slots[name]
            count = slot.shape[0]
            if not count:
                continue
            self._mark_used(slot)
            self.buffer_uses.append((slot.expr,))
            status = f"{self.scope.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
            left = self.names.assign("remaining", fallback="remaining")
            index = self.names.assign("part", fallback="part")
            value = f"{slot.expr}[{index}]"
            self._emit(
                (
                    f"""{{
    uint64_t {left} = {total};
    for (size_t {index} = 0; {index} < {count}u; ++{index}) {{
        if ({value} < 0 || (uint64_t){value} > {left}) return {status};
        {left} -= (uint64_t){value};
    }}
    if ({left} != 0) return {status};
}}""",
                ),
                name,
            )

    def _plan_weights(self) -> None:
        """Embed the initializers the emitted code actually reads, in graph order.

        One already bound to a buffer is left alone: a function body takes the operands its
        caller fixes as initializers so that folding can read them, and the caller's own
        buffer already holds those bytes.
        """
        referenced = Counter(
            name for node in self.graph.node for name in node.input if name
        )
        for node in self.graph.node:
            referenced.update(outer_scope_names(node))
        referenced.update(entry.name for entry in self.graph.output)
        uniform = self.prepared.scalar_weights
        for initializer in (*self.graph.initializer, *uniform.values()):
            if initializer.name not in referenced or initializer.name in self.slots:
                continue
            symbol = self._storage_symbol("w", initializer.name)
            stored = uniform.get(initializer.name, initializer)
            shape = tuple(initializer.dims)
            if initializer.name not in self.constants:
                _, shape = self._tensor_type(
                    initializer.name, f"weight `{initializer.name}`"
                )
            self.slots[initializer.name] = _Slot(
                symbol,
                initializer.data_type,
                shape,
                private_weight=referenced[initializer.name] == 1,
            )
            self.weights.append(
                StaticBuffer(
                    initializer.name,
                    symbol,
                    initializer.data_type,
                    tuple(stored.dims),
                    stored,
                )
            )

    def _plan_outputs(self) -> tuple[tuple[IOTensor, ...], list[str]]:
        """Give every graph output a parameter, copying into it where it aliases a buffer.

        An output a node computes is written straight into the caller's buffer, and every
        downstream consumer reads it from there. One that aliases an input, a folded
        constant or an earlier output is copied instead, after all nodes have run.
        """
        produced = {
            name: node.name or f"<unnamed {node.op_type}>"
            for node in self.graph.node
            for name in node.output
            if name
        }
        outputs = []
        copies = []
        for entry in self.graph.output:
            source = self.slots.get(entry.name)
            c_name = self.names.assign(entry.name, fallback="output")
            if source is None:
                if entry.name not in produced:
                    raise CompileError(
                        f"Graph `{graph_label(self.graph)}`: output `{entry.name}` is not "
                        "produced by any node, input or initializer."
                    )
                elem_type, shape = self._tensor_type(
                    entry.name, f"output `{entry.name}`"
                )
                self.slots[entry.name] = _Slot(c_name, elem_type, shape)
            else:
                elem_type, shape = source.elem_type, source.shape
                count = math.prod(shape)
                if count:
                    self.referenced.add(c_name)
                    self._mark_used(source)
                    copies.append(
                        f"memcpy({c_name}, {source.expr}, "
                        f"{count}u * sizeof(*{c_name}));"
                    )
            outputs.append(
                self._io_tensor(
                    entry.name,
                    c_name,
                    "OUTPUT",
                    elem_type,
                    shape,
                    owner=produced.get(entry.name, ""),
                )
            )
        return tuple(outputs), copies

    def _emit_node(self, node: NodeProto) -> None:
        """Compile one node: its native kernel, else its ONNX function body, else an error."""
        label = node.name or f"<unnamed {node.op_type}>"
        domain = normalize_domain(node.domain)
        opset_version = self.prepared.opsets.get(domain)
        if opset_version is None:
            raise CompileError(
                f"Graph `{graph_label(self.graph)}`: node `{label}` uses domain "
                f"`{display_domain(domain)}`, which the model does not import an opset for."
            )
        if (
            node.op_type == "ConstantOfShape"
            and node.output
            and node.output[0] in self.prepared.scalar_weights
        ):
            return
        if (
            domain == ""
            and node.op_type == "Loop"
            and node.output
            and node.output[0] in self.prepared.sequence_loops
        ):
            self._emit_sequence_loop(node, label)
            return
        if (
            domain == ""
            and node.op_type == "SequenceEmpty"
            and len(node.output) == 1
            and node.output[0] in self.prepared.views
        ):
            name = node.output[0]
            if any(out.name == name for out in self.graph.output):
                target = _bound(self._write_ref(name)).expr
                self.referenced.add(target)
                status = f"{self.scope.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
                self._emit(
                    (
                        f"if (!{target}) return {status};",
                        f"{target}->items = NULL;",
                        f"{target}->count = 0;",
                        f"{target}->present = 1;",
                    ),
                    label,
                )
            return
        inputs = tuple(self._read_ref(name, label) for name in node.input)
        outputs = tuple(self._write_ref(name) for name in node.output)
        if (
            node.op_type in {"Optional", "SequenceConstruct"}
            and len(node.output) == 1
            and node.output[0] in self.prepared.views
        ):
            self._emit_construct(inputs, _bound(outputs[0]), label)
            return
        if node.input and node.input[0] in self.prepared.views:
            if node.op_type == "OptionalHasElement":
                self._emit_optional(node, _bound(inputs[0]), _bound(outputs[0]), label)
                return
            if node.op_type == "SequenceMap":
                self._emit_map(
                    tuple(_bound(t) for t in inputs),
                    tuple(_bound(t) for t in outputs),
                    label,
                )
                return
            self._emit_view(node, inputs, _bound(outputs[0]), label)
            return
        if any(ref is not None and ref.nullable for ref in inputs):
            if (
                domain != ""
                or opset_version < 15
                or node.op_type not in {"OptionalGetElement", "OptionalHasElement"}
                or len(inputs) != 1
                or len(outputs) != 1
            ):
                raise CompileError(
                    f"Node `{label}`: only OptionalGetElement and OptionalHasElement "
                    "can read an optional tensor input."
                )
            self._emit_optional(node, _bound(inputs[0]), _bound(outputs[0]), label)
            return
        if domain == "" and node.op_type in {"Loop", "Scan"}:
            self._emit_loop(node, inputs, tuple(_bound(out) for out in outputs), label)
            return
        if domain == "" and node.op_type == "If":
            self._emit_if(node, _bound(inputs[0]), outputs, label)
            return
        spec = KERNELS.select(domain, node.op_type, opset_version)
        if spec is not None:
            self._emit_kernel(spec, node, domain, opset_version, inputs, outputs, label)
        elif not self._expand_node(node, domain, opset_version, label, inputs, outputs):
            raise KERNELS.unsupported_op_error(
                domain, node.op_type, opset_version, node_name=label
            )

    def _shape_table(self, shape: tuple[int, ...]) -> str:
        if not shape:
            return "NULL"
        if shape in self.shape_tables:
            return self.shape_tables[shape]
        symbol = self._storage_symbol("shape", "item")
        tensor = helper.make_tensor(symbol, TensorProto.INT64, [len(shape)], shape)
        self.weights.append(
            StaticBuffer(symbol, symbol, TensorProto.INT64, (len(shape),), tensor)
        )
        self.referenced.add(symbol)
        self.shape_tables[shape] = symbol
        return symbol

    def _emit_construct(
        self, inputs: tuple[TensorRef | None, ...], result: TensorRef, label: str
    ) -> None:
        status = f"{self.scope.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
        target = result.expr
        self.referenced.add(target)
        self._emit((f"if (!{target}) return {status};",), label)
        if not any(inputs):
            self._emit((f"{target}->present = 0;",), label)
            return
        for i, operand in enumerate(inputs):
            item = _bound(operand)
            if item.nullable or any(buf.symbol == item.expr for buf in self.scratch):
                raise CompileError("A sequence cannot borrow temporary storage.")
            self.referenced.add(item.expr)
            dims = self._shape_table(item.shape)
            self._emit(
                (
                    f"{target}[{i}].items = NULL;",
                    f"{target}[{i}].count = 1;",
                    f"{target}[{i}].repeat.data = {item.expr};",
                    f"{target}[{i}].repeat.shape = {dims};",
                    f"{target}[{i}].repeat.rank = {len(item.shape)}u;",
                    f"{target}[{i}].present = 1;",
                ),
                label,
            )

    def _literal_item(self, name: str, value: TensorProto) -> str:
        symbol = self._storage_symbol("sequence", "data")
        shape = tuple(value.dims)
        self.weights.append(StaticBuffer(name, symbol, value.data_type, shape, value))
        self.referenced.add(symbol)
        dims = self._shape_table(shape)
        return f"{{{symbol}, {dims}, {len(shape)}u}}"

    def _literal_view(self, name: str, value: TensorProto, label: str) -> TensorRef:
        fields = self._literal_item(name, value)
        item = self.names.assign("item", fallback="item")
        view = self.names.assign("view", fallback="view")
        self._emit(
            (
                f"const fnnx_tensor_view {item} = {fields};",
                f"const fnnx_sequence_view {view} = {{&{item}, 1}};",
            ),
            label,
        )
        return TensorRef(name, value.data_type, (1,), f"(&{view})")

    def _sequence_default(
        self, source: TensorRef, values: tuple[TensorProto, ...], count: str, label: str
    ) -> TensorRef:
        status = f"{self.scope.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
        self._emit((f"if (!{source.expr} && !{count}) return {status};",), label)
        items = "NULL"
        if values:
            items = self.names.assign("defaults", fallback="defaults")
            self.default_item_count += len(values)
            self._emit(
                (
                    f"static const fnnx_tensor_view {items}[{len(values)}] = {{",
                    *(f"    {self._literal_item(source.name, v)}," for v in values),
                    "};",
                ),
                label,
            )
        initial = self.names.assign("initial", fallback="initial")
        selected = self.names.assign("selected", fallback="selected")
        self._emit(
            (
                f"const fnnx_sequence_view {initial} = {{{items}, {len(values)}u}};",
                f"const fnnx_sequence_view* {selected} = {source.expr} ? {source.expr} : &{initial};",
            ),
            label,
        )
        return TensorRef(source.name, source.elem_type, source.shape, selected)

    def _emit_sequence_loop(self, node: NodeProto, label: str) -> None:
        loop = self.prepared.sequence_loops[node.output[0]]
        limit = _bound(self._read_ref(node.input[0], label))
        condition = self._read_ref(node.input[1], label)
        guard = f"{condition.expr}[0] && " if condition else ""
        count = self.names.assign("trip_count", fallback="count")
        status = f"{self.scope.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
        self._emit(
            (
                "{",
                f"size_t {count} = 0;",
                f"if ({guard}{limit.expr}[0] > 0) {{",
                f"    if ((uint64_t){limit.expr}[0] > SIZE_MAX) return {status};",
                f"    {count} = (size_t){limit.expr}[0];",
                "}",
            ),
            label,
        )
        sources = tuple(
            self._literal_view(name, loop.literals[name], label)
            if name in loop.literals
            else _bound(self._read_ref(name, label))
            for name in loop.sources
        )
        for ref in sources:
            if not self.prepared.views[ref.name].singleton:
                self._emit(
                    (f"if ({count} > {ref.expr}->count) return {status};",), label
                )
        refs = [limit, *sources]
        if condition:
            refs.append(condition)
        for name, initial in zip(node.output, loop.prefixes, strict=True):
            result = _bound(self._write_ref(name))
            prefix = _bound(self._read_ref(initial, label)) if initial else None
            if prefix:
                refs.append(prefix)
                if name in loop.defaults:
                    prefix = self._sequence_default(
                        prefix, loop.defaults[name], count, label
                    )
            refs.append(result)
            self._emit_map_result(sources, result, count, prefix, label)
        self._emit(("}",), label)
        self.referenced.update(t.expr for t in refs)
        self.buffer_uses.append(tuple(t.expr for t in refs))

    def _emit_map(
        self, inputs: tuple[TensorRef, ...], outputs: tuple[TensorRef, ...], label: str
    ) -> None:
        status = f"{self.scope.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
        count = f"{inputs[0].expr}->count"
        views = self.prepared.views
        self.referenced.update(t.expr for t in (*inputs, *outputs))
        for ref in inputs[1:]:
            if not views[ref.name].singleton:
                self._emit(
                    (f"if ({ref.expr}->count != {count}) return {status};",), label
                )
        for out in outputs:
            self._emit_map_result(inputs, out, count, None, label)

    def _emit_map_result(
        self,
        inputs: tuple[TensorRef, ...],
        out: TensorRef,
        count: str,
        prefix: TensorRef | None,
        label: str,
    ) -> None:
        status = f"{self.scope.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
        views = self.prepared.views
        target = views[out.name]
        action = target.action
        assert action is not None
        args = tuple(inputs[i] for i in action.operands)
        specs = tuple(views[t.name] for t in args)
        if not target.needs_storage:
            destination = out.expr
            self._emit((f"if (!{out.expr}) return {status};",), label)
            if prefix:
                self._emit(
                    transfer_sequence(prefix.expr, out.expr, True, status), label
                )
                destination = f"({out.expr}+1)"
            item = args[0].expr
            if specs[0].singleton:
                self._emit(
                    (
                        f"{destination}->items = NULL;",
                        f"{destination}->repeat = {item}->items[0];",
                    ),
                    label,
                )
            else:
                self._emit((f"{destination}->items = {item}->items;",), label)
            self._emit(
                (f"{destination}->count = {count};", f"{destination}->present = 1;"),
                label,
            )
            return
        symbol = self._storage_symbol("map", out.name)
        self.functions[symbol] = CFunction(symbol, map_kernel(symbol, target, specs))
        params = ", ".join(
            (
                out.expr,
                count,
                prefix.expr if prefix else "NULL",
                *(t.expr for t in args),
            )
        )
        self._emit((f"if ({symbol}({params})) return {status};",), label)

    def _emit_view(
        self,
        node: NodeProto,
        inputs: tuple[TensorRef | None, ...],
        result: TensorRef,
        label: str,
    ) -> None:
        source = _bound(inputs[0])
        status = f"{self.scope.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
        buffers = tuple(ref.expr for ref in (*inputs, result) if ref is not None)
        self.referenced.update(buffers)
        self.buffer_uses.append(buffers)
        if node.op_type == "SequenceLength":
            if result.shape or result.elem_type != TensorProto.INT64:
                raise CompileError("SequenceLength must return a scalar int64.")
            self._emit(
                (
                    "#if SIZE_MAX > INT64_MAX",
                    f"if ({source.expr}->count > INT64_MAX) return {status};",
                    "#endif",
                    f"{result.expr}[0] = (int64_t){source.expr}->count;",
                ),
                label,
            )
            return
        if node.op_type == "SequenceInsert":
            item = _bound(inputs[1])
            index = inputs[2] if len(inputs) > 2 else None
            statements = insert_sequence(
                source.expr,
                result.expr,
                item.expr,
                len(item.shape),
                self._shape_table(item.shape),
                index.expr if index else None,
                status,
                self.names,
            )
        else:
            statements = transfer_sequence(
                source.expr,
                result.expr,
                node.op_type == "OptionalGetElement",
                status,
            )
        self._emit(statements, label)

    def _emit_optional(
        self, node: NodeProto, source: TensorRef, result: TensorRef, label: str
    ) -> None:
        self.buffer_uses.append((source.expr, result.expr))
        self.referenced.add(source.expr)
        if node.op_type == "OptionalHasElement":
            if result.shape or result.elem_type != TensorProto.BOOL:
                raise CompileError(f"Node `{label}`: expected a scalar boolean.")
            self.referenced.add(result.expr)
            self._emit((f"{result.expr}[0] = ({source.expr} != NULL);",), label)
            return
        if source.elem_type != result.elem_type or source.shape != result.shape:
            raise CompileError(f"Node `{label}`: incompatible optional tensor layout.")
        status = f"{self.scope.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
        self._emit((f"if ({source.expr} == NULL) {{ return {status}; }}",), label)
        if result.elem_count:
            self.referenced.add(result.expr)
            self._emit(
                (
                    f"memcpy({result.expr}, {source.expr}, {result.elem_count}u * sizeof(*{result.expr}));",
                ),
                label,
            )

    def _emit_loop(
        self,
        node: NodeProto,
        inputs: tuple[TensorRef | None, ...],
        outputs: tuple[TensorRef, ...],
        label: str,
    ) -> None:
        if self.depth >= MAX_EXPANSION_DEPTH:
            raise CompileError(f"Node `{label}`: too many nested control-flow bodies.")
        if node.op_type == "Scan":
            graph, plan = plan_scan(
                node,
                self.prepared.opsets[""],
                tuple(_bound(t) for t in (inputs[1:] if inputs[0] is None else inputs)),
                outputs,
                self.names,
                self.scope.prefix,
                constants=self.constants,
                runtime_shapes=bool(self.runtime_dims),
                time=self.scan_time if self.depth == 0 else None,
            )
        else:
            graph = node.attribute[0].g
            plan = plan_loop(
                inputs, outputs, self.names, self.scope.prefix, self.constants
            )
        captures = tuple(
            _bound(self._read_ref(name, label)) for name in sorted(free_names(graph))
        )
        for ref in plan.scratch:
            self.scratch.append(
                StaticBuffer(ref.name, ref.expr, ref.elem_type, ref.shape, None)
            )
        # Captures, states and count limits can be read again on every back edge.
        pinned = tuple(
            ref.expr
            for ref in (*inputs, *outputs, *captures, *plan.scratch)
            if ref is not None
        )
        self.referenced.update(plan.referenced)
        begin = len(self.buffer_uses)
        self.buffer_uses.append(pinned)
        self._emit(plan.before, label)
        try:
            expansion = expand_subgraph(
                graph, captures, self.prepared.opsets, self.constants, plan.arguments
            )
            self._emit_expansion(
                expansion, (*plan.arguments, *captures), plan.results, label
            )
        except CompileError as error:
            raise CompileError(
                f"Node `{label}`, {node.op_type} body: {error}"
            ) from error
        self._emit(plan.after, label)
        self.pins.append(PinnedRange(begin, len(self.buffer_uses), pinned))
        self.buffer_uses.append(pinned)

    def _emit_if(
        self,
        node: NodeProto,
        condition: TensorRef,
        outputs: tuple[TensorRef | None, ...],
        label: str,
    ) -> None:
        if self.depth >= MAX_EXPANSION_DEPTH:
            raise CompileError(f"Node `{label}`: too many nested control-flow bodies.")
        self.referenced.add(condition.expr)
        self.buffer_uses.append((condition.expr,))
        self._emit((f"if ({condition.expr}[0]) {{",), label)
        branches = {a.name: a.g for a in node.attribute}
        for key in ("then_branch", "else_branch"):
            if key == "else_branch":
                self._emit(("} else {",), label)
            graph = branches[key]
            names = sorted(free_names(graph))
            captures = tuple(_bound(self._read_ref(name, label)) for name in names)
            try:
                expansion = expand_subgraph(
                    graph, captures, self.prepared.opsets, self.constants
                )
                self._emit_expansion(expansion, captures, outputs, label)
            except CompileError as error:
                raise CompileError(f"Node `{label}`, {key}: {error}") from error
        self._emit(("}",), label)

    def _emit_kernel(
        self,
        spec: KernelSpec[KernelGenerator],
        node: NodeProto,
        domain: str,
        opset_version: int,
        inputs: tuple[TensorRef | None, ...],
        outputs: tuple[TensorRef | None, ...],
        label: str,
    ) -> None:
        context = NodeContext(
            node=node,
            domain=domain,
            opset_version=opset_version,
            since_version=spec.since_version,
            prefix=self.scope.prefix,
            inputs=inputs,
            outputs=outputs,
            constants=self.constants,
            runtime_shapes=bool(self.runtime_dims),
        )
        emission = spec.generator(context)
        self.requires_rng |= emission.requires_rng
        self.prechecks.extend(emission.prechecks)
        for function in emission.functions:
            self._add_function(function)
        for constant in emission.constants:
            self._embed_constant(constant)
        for buffer in emission.scratch:
            self._reserve_scratch(buffer)
        # A kernel can emit multiple statements. Its operands overlap for the entire call.
        self.buffer_uses.append(
            tuple(
                ref.expr
                for ref in (*context.inputs, *context.outputs)
                if ref is not None
            )
            + tuple(work.symbol for work in emission.scratch if work.call_local)
        )
        # A subgraph's inputs, captures and results belong to its caller.
        # Only temporaries created in this scope can trade storage here.
        self.inplace_pairs.extend(
            (source, target)
            for source, target in emission.inplace_pairs
            if source in self.local_buffers and target in self.local_buffers
        )
        self._mark_emitted(context, emission.statements)
        statements = emission.statements
        # A C99 compound literal lives until its enclosing block ends. End
        # shape and stride arrays at the call so the next kernel can reuse stack.
        if any("[]){" in statement for statement in statements):
            statements = ("{", *statements, "}")
        self._emit(statements, label)

    def _expand_node(
        self,
        node: NodeProto,
        domain: str,
        opset_version: int,
        label: str,
        inputs: tuple[TensorRef | None, ...],
        outputs: tuple[TensorRef | None, ...],
    ) -> bool:
        """Compile the node through the function body ONNX defines for its op.

        False means ONNX defines no body, leaving the node unsupported. Anything the body
        itself cannot compile is an error naming the node it was expanded for, so a failure
        several expansions deep still points back at the model's own node.
        """
        if self.depth >= MAX_EXPANSION_DEPTH:
            raise CompileError(
                f"Node `{label}`: ONNX function bodies nested more than "
                f"{MAX_EXPANSION_DEPTH} levels deep; `{node.op_type}` (domain "
                f"`{display_domain(domain)}`) does not expand into primitive ops."
            )
        input_types = tuple(
            None
            if ref is None
            else helper.make_tensor_type_proto(ref.elem_type, list(ref.shape))
            for ref in inputs
        )
        # The values the graph fixes go with the types: a body that computes its own result
        # shape from an operand needs the operand, not just its extents.
        input_values = {
            index: self.constants[ref.name]
            for index, ref in enumerate(inputs)
            if ref is not None and ref.name in self.constants
        }
        try:
            expansion = expand_function(
                node, domain, opset_version, input_types, input_values
            )
            if expansion is None:
                return False
            self._emit_expansion(expansion, inputs, outputs, label)
        except CompileError as error:
            raise CompileError(
                f"Node `{label}`: compiling the ONNX function body of `{node.op_type}` "
                f"(domain `{display_domain(domain)}`, opset version {opset_version}) "
                f"failed: {error}"
            ) from error
        return True

    def _emit_expansion(
        self,
        expansion: Expansion,
        inputs: tuple[TensorRef | None, ...],
        outputs: tuple[TensorRef | None, ...],
        label: str,
    ) -> None:
        """Emit a prepared function body against the expanded node's own buffers.

        The body is a graph of its own — its tensor names, types and opsets are unrelated to
        the enclosing graph's — so it is compiled in a scope of its own, with only the
        caller's buffers shared: the body writes its outputs straight into them.
        """
        outer = (self.prepared, self.types, self.constants, self.slots)
        outer_buffers = self.local_buffers
        graph = expansion.prepared.model.graph
        self.prepared = expansion.prepared
        self.types = tensor_types(graph)
        self.constants = _initializers(graph)
        self.slots = {}
        self.local_buffers = set()
        self.depth += 1
        try:
            for name, index in expansion.inputs:
                self.slots[name] = _slot_for(_bound(inputs[index]))
            self._check_extents()
            self._plan_weights()
            for name, index in expansion.outputs:
                ref = _bound(outputs[index])
                self._bind_body_output(name, ref, outer[0].views.get(ref.name))
            for node in graph.node:
                self._emit_node(node)
            for name, index in expansion.outputs:
                self._copy_body_output(name, _bound(outputs[index]), label)
        finally:
            self.prepared, self.types, self.constants, self.slots = outer
            self.local_buffers = outer_buffers
            self.depth -= 1

    def _bind_body_output(
        self, name: str, ref: TensorRef, view: SequenceViewSpec | None
    ) -> None:
        """Point a body output at the caller's buffer, so the body writes straight into it.

        A name the body already binds — an input it passes through, or a constant folding
        resolved it to — keeps that binding and is copied out afterwards instead.
        """
        branch = self.prepared.views.get(name)
        if view or branch:
            if not view or not branch:
                raise CompileError("If cannot mix tensor and sequence outputs.")
            verify_branch_view(view, branch)
            self.slots[name] = _slot_for(ref)
            if branch.parts < ref.shape[0]:
                status = f"{self.scope.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
                counter = self.names.assign("part", fallback="part")
                self._emit(
                    (
                        f"if (!{ref.expr}) return {status};",
                        f"for (size_t {counter} = {branch.parts}u; {counter} < {ref.shape[0]}u; ++{counter}) {{",
                        f"    {ref.expr}[{counter}].count = 0;",
                        f"    {ref.expr}[{counter}].items = NULL;",
                        f"    {ref.expr}[{counter}].present = 1;",
                        "}",
                    ),
                    name,
                )
            return
        declared = self._tensor_type(name, f"output `{name}`")
        if declared != (ref.elem_type, ref.shape):
            raise CompileError(
                f"the body computes `{name}` as "
                f"{element_type_name(declared[0])}{list(declared[1])}, but the node's "
                f"output is {element_type_name(ref.elem_type)}{list(ref.shape)}."
            )
        self.slots.setdefault(name, _slot_for(ref))

    def _copy_body_output(self, name: str, ref: TensorRef, label: str) -> None:
        slot = self.slots[name]
        count = math.prod(slot.shape)
        if slot.expr == ref.expr or not count:
            return
        self.referenced.add(ref.expr)
        self._mark_used(slot)
        self.buffer_uses.append((ref.expr, slot.expr))
        self._emit(
            (f"memcpy({ref.expr}, {slot.expr}, {count}u * sizeof(*{ref.expr}));",),
            label,
        )

    def _mark_emitted(self, context: NodeContext, statements: tuple[str, ...]) -> None:
        """Record the buffers the emitted call sites actually name.

        An operand the kernel drops — Gemm's `C` when beta is zero, say — must not keep a
        weight or an entrypoint parameter alive, or the artifact stops building under
        `-Wunused-const-variable` and `-Wunused-parameter`.
        """
        text = "\n".join(statements)
        for ref in (*context.inputs, *context.outputs):
            if ref is not None and re.search(rf"\b{re.escape(ref.expr)}\b", text):
                self.referenced.add(ref.expr)

    def _read_ref(self, name: str, node_label: str) -> TensorRef | None:
        if not name:
            return None
        slot = self.slots.get(name)
        if slot is None:
            raise CompileError(
                f"Graph `{graph_label(self.graph)}`: node `{node_label}` reads tensor "
                f"`{name}`, which no input, initializer or preceding node defines."
            )
        value = self.types.get(name)
        nullable = value is not None and value.HasField("optional_type")
        return TensorRef(
            name,
            slot.elem_type,
            slot.shape,
            slot.expr,
            nullable=nullable,
            string_parts=self.string_parts.get(name, 1) if self.depth == 0 else 1,
            uniform=name in self.prepared.scalar_weights,
            private_weight=slot.private_weight,
            map_key=value.map_type.key_type
            if value and value.HasField("map_type")
            else None,
        )

    def _write_ref(self, name: str) -> TensorRef | None:
        if not name:
            return None
        parts = self.string_parts.get(name, 1) if self.depth == 0 else 1
        slot = self.slots.get(name)
        if slot is None:
            elem_type, shape = self._tensor_type(name, f"tensor `{name}`")
            symbol = self._storage_symbol("t", name)
            self.local_buffers.add(symbol)
            slot = _Slot(symbol, elem_type, shape)
            self.slots[name] = slot
            storage_shape = (*shape, parts) if parts > 1 else shape
            self.scratch.append(
                StaticBuffer(name, symbol, elem_type, storage_shape, None)
            )
        sequence = self.prepared.sequences.get(name)
        return TensorRef(
            name,
            slot.elem_type,
            slot.shape,
            slot.expr,
            self.lengths.get(slot.expr),
            sequence_width=sequence.width if sequence else None,
            string_parts=parts,
            string_buffer=self.string_buffers.get(name) if self.depth == 0 else None,
        )

    def _add_function(self, function: CFunction) -> None:
        existing = self.functions.get(function.name)
        if existing is not None:
            if existing.definition != function.definition:
                raise CompileError(
                    f"Kernel `{function.name}` was emitted twice with different "
                    "definitions; a kernel name must encode everything its code "
                    "depends on."
                )
            return
        if self.names.is_taken(function.name):
            # Kernel names are composed from the prefix rather than handed out by
            # `self.names`, so that nodes sharing a kernel agree on it; a tensor that
            # sanitizes to the same identifier would shadow the function inside the
            # entrypoint, and the build would fail on an opaque C diagnostic.
            raise CompileError(
                f"Kernel `{function.name}` collides with the identifier already emitted "
                f"for a tensor of that name in graph `{graph_label(self.graph)}`; "
                "compile with an explicit `prefix` to keep the two apart."
            )
        self.functions[function.name] = function

    def _embed_constant(self, constant: ConstantData) -> None:
        """Embed a table a kernel reads from its attributes, once per distinct table.

        It is a weight in every way that matters — `static const` data the call site names,
        counted in the reported footprint — so it is planned as one; what differs is only
        that it comes from an attribute rather than from an initializer.
        """
        existing = self.constants_data.get(constant.symbol)
        if existing is not None:
            if existing.SerializeToString() != constant.tensor.SerializeToString():
                raise CompileError(
                    f"Constant table `{constant.symbol}` was emitted twice with different "
                    "contents; its symbol must encode everything the data depends on."
                )
        else:
            if self.names.is_taken(constant.symbol):
                # Composed from the prefix rather than handed out by `self.names`, so that
                # nodes reading the same table agree on it; a tensor sanitizing to the same
                # identifier would shadow the data inside the entrypoint.
                raise CompileError(
                    f"Constant table `{constant.symbol}` collides with the identifier "
                    f"already emitted for a tensor of that name in graph "
                    f"`{graph_label(self.graph)}`; compile with an explicit `prefix` to "
                    "keep the two apart."
                )
            self.constants_data[constant.symbol] = constant.tensor
            self.weights.append(
                StaticBuffer(
                    constant.symbol,
                    constant.symbol,
                    constant.tensor.data_type,
                    tuple(constant.tensor.dims),
                    constant.tensor,
                )
            )
        self.referenced.add(constant.symbol)

    def _reserve_scratch(self, buffer: ScratchBuffer) -> None:
        """Set aside the working storage a kernel asked for, as one static buffer.

        Nodes calling the same kernel at different shapes ask for different amounts, so the
        buffer grows to the largest of them rather than being reserved once per node; they
        run one after another, which is what makes sharing it safe.
        """
        reserved = self.kernel_scratch.get(buffer.symbol)
        if reserved is not None and reserved.elem_type != buffer.elem_type:
            raise CompileError(
                f"Kernel scratch `{buffer.symbol}` was reserved at two element types; a "
                "scratch symbol must encode everything its storage depends on."
            )
        if reserved is not None and reserved.call_local != buffer.call_local:
            raise CompileError(
                f"Kernel scratch `{buffer.symbol}` has conflicting lifetimes."
            )
        if reserved is None and self.names.is_taken(buffer.symbol):
            # Composed from the prefix rather than handed out by `self.names`, for the
            # reason kernel names are; a tensor sanitizing to the same identifier would
            # shadow the buffer inside the entrypoint.
            raise CompileError(
                f"Kernel scratch `{buffer.symbol}` collides with the identifier already "
                f"emitted for a tensor of that name in graph `{graph_label(self.graph)}`; "
                "compile with an explicit `prefix` to keep the two apart."
            )
        if reserved is None or reserved.elem_count < buffer.elem_count:
            grown = StaticBuffer(
                buffer.symbol,
                buffer.symbol,
                buffer.elem_type,
                (buffer.elem_count,),
                None,
                call_local=buffer.call_local,
            )
            if reserved is None:
                self.scratch.append(grown)
            else:
                self.scratch[self.scratch.index(reserved)] = grown
            self.kernel_scratch[buffer.symbol] = grown
        self.referenced.add(buffer.symbol)

    def _mark_used(self, slot: _Slot) -> None:
        self.referenced.add(slot.expr)

    def _io_tensor(
        self,
        name: str,
        c_name: str,
        role: str,
        elem_type: int,
        shape: tuple[int, ...],
        owner: str = "",
    ) -> IOTensor:
        macro = f"{self.prefix.upper()}_{role}_{c_name.upper()}"
        axis = self.prepared.output_axes.get(name) if role == "OUTPUT" else None
        sequence = self.prepared.sequences.get(name)
        sequence_axis = sequence.axis if sequence else None
        if axis is not None or sequence_axis is not None:
            self.lengths[c_name] = self.names.assign(
                f"{c_name}_length", fallback="length"
            )
        string_buffer = None
        if role == "OUTPUT" and name in self.buffer_sources:
            string_buffer = self.names.assign(f"{c_name}_bytes", fallback="bytes_out")
            required = self.names.assign(f"{c_name}_required", fallback="required")
            self.string_buffers[name] = (string_buffer, required)
        return IOTensor(
            name,
            c_name,
            macro,
            elem_type,
            shape,
            owner=owner,
            length_axis=axis,
            length_name=self.lengths.get(c_name),
            nullable=role == "INPUT" and self.types[name].HasField("optional_type"),
            sequence_axis=sequence_axis,
            sequence_keepdims=sequence.keepdims if sequence else True,
            sequence_count=sequence.vector_count if sequence else None,
            string_parts=self.string_parts.get(name, 1),
            string_buffer=string_buffer,
            string_buffer_source=self.buffer_sources.get(name),
            view=self.prepared.views.get(name),
            map_key=self.types[name].map_type.key_type
            if self.types[name].HasField("map_type")
            else None,
        )

    def _storage_symbol(self, kind: str, name: str) -> str:
        return self.names.assign(
            f"{self.prefix}_{kind}_{name}", fallback=f"{self.prefix}_{kind}"
        )

    def _tensor_type(self, name: str, role: str) -> tuple[int, tuple[int, ...]]:
        if name in self.prepared.views:
            view = self.prepared.views[name]
            return view.dtype, (view.parts or 1,)
        type_proto = self.types.get(name)
        if type_proto is not None and type_proto.HasField("map_type"):
            return type_proto.map_type.value_type.tensor_type.elem_type, ()
        if type_proto is not None and type_proto.HasField("optional_type"):
            type_proto = type_proto.optional_type.elem_type
        shape = static_shape(type_proto)
        if type_proto is None or shape is None:
            raise CompileError(
                f"Graph `{graph_label(self.graph)}`: {role} has no static tensor type."
            )
        return type_proto.tensor_type.elem_type, shape
