"""Lower internal, statically indexed tensor sequences without a sequence ABI."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from itertools import count

from onnx import GraphProto, NodeProto, TensorProto, TypeProto, defs, helper
from onnx.numpy_helper import to_array

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.branches import graph_names
from fnnx.extras.compilers.c.onnx.folding import outer_scope_names
from fnnx.extras.compilers.c.onnx.loader import normalize_domain
from fnnx.extras.compilers.c.onnx.shapes import static_shape, tensor_types

_PRODUCERS = {
    "SequenceEmpty",
    "SequenceConstruct",
    "SplitToSequence",
    "SequenceErase",
    "SequenceInsert",
}
_CONSUMERS = {
    "SequenceAt",
    "SequenceLength",
    "ConcatFromSequence",
    "SequenceErase",
    "SequenceInsert",
}
_MAX_ITEMS = 4096
_MAX_REFERENCES = 65536


@dataclass(frozen=True)
class _Piece:
    source: str
    axis: int
    start: int
    stop: int
    squeeze: bool


@dataclass(frozen=True)
class _Sequence:
    dtype: int
    items: tuple[str | _Piece, ...]


def _position(value: TensorProto | None, length: int, node: NodeProto) -> int | None:
    if value is None:
        return None
    if value.data_type not in (TensorProto.INT32, TensorProto.INT64) or value.dims:
        raise CompileError(
            f"Node `{node.name}`: {node.op_type} position must be an integer scalar."
        )
    index = int(to_array(value).item())
    upper = length if node.op_type == "SequenceInsert" else length - 1
    if not -length <= index <= upper:
        raise CompileError(
            f"Node `{node.name}`: {node.op_type} position {index} outside sequence of length {length}."
        )
    return index if index >= 0 else index + length


def _partition(
    node: NodeProto, source: TypeProto, constants: Mapping[str, TensorProto]
) -> _Sequence | None:
    shape = static_shape(source)
    attrs = {a.name: a.i for a in node.attribute}
    axis = attrs.get("axis", 0)
    if not shape or not -len(shape) <= axis < len(shape):
        return None
    axis %= len(shape)
    width = shape[axis]
    squeeze = attrs.get("keepdims", 1) == 0
    lengths: list[int] | None = None
    step = 1
    if len(node.input) > 1 and node.input[1]:
        split = constants.get(node.input[1])
        if (
            split is None
            or split.data_type not in (TensorProto.INT32, TensorProto.INT64)
            or len(split.dims) > 1
            or math.prod(split.dims) > _MAX_ITEMS
        ):
            return None
        # The keepdims attribute applies only to the implicit unit split.
        squeeze = False
        if split.dims:
            lengths = [int(value) for value in to_array(split)]
            if sum(lengths) != width or any(value < 0 for value in lengths):
                raise CompileError(
                    f"Node `{node.name}`: invalid SplitToSequence lengths."
                )
        else:
            step = int(to_array(split).item())
            if step <= 0:
                raise CompileError(
                    f"Node `{node.name}`: SplitToSequence chunk size must be positive."
                )
    if lengths is None:
        if width > step * _MAX_ITEMS:
            return None
        lengths = [min(step, width - i) for i in range(0, width, step)]
    pieces = []
    offset = 0
    for length in lengths:
        pieces.append(_Piece(node.input[0], axis, offset, offset + length, squeeze))
        offset += length
    return _Sequence(source.tensor_type.elem_type, tuple(pieces))


@dataclass
class _Plan:
    version: int
    types: Mapping[str, TypeProto]
    constants: Mapping[str, TensorProto]
    names: Iterator[str]
    inputs: set[str]
    split_totals: dict[str, int] = field(default_factory=dict)
    lengths: dict[str, int] = field(default_factory=dict)
    sequences: dict[str, _Sequence] = field(default_factory=dict)
    nodes: list[NodeProto] = field(default_factory=list)
    tensors: list[TensorProto] = field(default_factory=list)
    pieces: dict[_Piece, str] = field(default_factory=dict)
    references: int = 0

    def _index(self, value: int, *, scalar: bool = False) -> str:
        name = next(self.names)
        self.tensors.append(
            helper.make_tensor(name, TensorProto.INT64, [] if scalar else [1], [value])
        )
        return name

    def _materialize(self, item: str | _Piece) -> str:
        if isinstance(item, str):
            return item
        if item not in self.pieces:
            name = self.pieces[item] = next(self.names)
            if item.squeeze:
                self.nodes.append(
                    helper.make_node(
                        "Gather",
                        [item.source, self._index(item.start, scalar=True)],
                        [name],
                        axis=item.axis,
                    )
                )
            else:
                self.nodes.append(
                    helper.make_node(
                        "Slice",
                        [
                            item.source,
                            self._index(item.start),
                            self._index(item.stop),
                            self._index(item.axis),
                        ],
                        [name],
                    )
                )
        return self.pieces[item]

    def _produce(self, node: NodeProto) -> _Sequence | None:
        if node.op_type == "SequenceEmpty":
            dtype = next(
                (a.i for a in node.attribute if a.name == "dtype"), TensorProto.FLOAT
            )
            return _Sequence(dtype, ())
        if node.op_type == "SequenceConstruct":
            if (
                not node.input
                or len(node.input) > _MAX_ITEMS
                or any(name not in self.types for name in node.input)
            ):
                return None
            dtypes = {self.types[name].tensor_type.elem_type for name in node.input}
            if len(dtypes) != 1 or 0 in dtypes:
                return None
            return _Sequence(dtypes.pop(), tuple(node.input))
        if not node.input:
            return None
        if node.op_type == "SplitToSequence":
            source = self.types.get(node.input[0])
            return None if source is None else _partition(node, source, self.constants)
        seq = self.sequences.get(node.input[0])
        if seq is None:
            return None
        insert = node.op_type == "SequenceInsert"
        length = len(seq.items)
        pos = 2 if insert else 1
        if len(node.input) > pos and node.input[pos]:
            index = _position(self.constants.get(node.input[pos]), length, node)
            if index is None:
                return None
        else:
            index = length if insert else length - 1
        if not insert:
            if not length:
                raise CompileError(
                    f"Node `{node.name}`: cannot erase from an empty sequence."
                )
            return _Sequence(seq.dtype, seq.items[:index] + seq.items[index + 1 :])
        if len(node.input) < 2 or length >= _MAX_ITEMS:
            return None
        added = self.types.get(node.input[1])
        if added is None or added.tensor_type.elem_type != seq.dtype:
            return None
        return _Sequence(
            seq.dtype, seq.items[:index] + (node.input[1],) + seq.items[index:]
        )

    def _runtime_partition(self, node: NodeProto) -> bool:
        # A vector split fixes the number of pieces even when individual lengths
        # are unknown. Only SequenceLength can consume such a partition here.
        source, split = node.input
        shape = static_shape(self.types.get(source))
        vector = static_shape(self.types.get(split))
        axis = next((a.i for a in node.attribute if a.name == "axis"), 0)
        if (
            split not in self.inputs
            or not shape
            or not -len(shape) <= axis < len(shape)
            or not vector
            or len(vector) != 1
            or self.types[split].tensor_type.elem_type
            not in (TensorProto.INT32, TensorProto.INT64)
        ):
            return False
        width = shape[axis]
        if (not vector[0] and width) or self.split_totals.setdefault(
            split, width
        ) != width:
            raise CompileError(f"Node `{node.name}`: incompatible split totals.")
        self.lengths[node.output[0]] = vector[0]
        return True

    def lower(self, node: NodeProto) -> bool:
        if len(node.output) != 1 or not node.output[0]:
            return False
        if (
            node.op_type == "SplitToSequence"
            and len(node.input) == 2
            and node.input[1]
            and node.input[1] not in self.constants
        ):
            return self._runtime_partition(node)
        if node.op_type in _PRODUCERS:
            sequence = self._produce(node)
            if sequence is None:
                return False
            self.references += len(sequence.items)
            self.sequences[node.output[0]] = sequence
            self.lengths[node.output[0]] = len(sequence.items)
            return self.references <= _MAX_REFERENCES
        if node.op_type == "SequenceLength" and node.input[0] in self.lengths:
            length = helper.make_tensor(
                node.output[0], TensorProto.INT64, [], [self.lengths[node.input[0]]]
            )
            self.nodes.append(
                helper.make_node("Constant", [], node.output, value=length)
            )
            return True
        if node.input[0] not in self.sequences:
            return False
        items = self.sequences[node.input[0]].items
        if node.op_type == "SequenceAt":
            if len(node.input) != 2:
                return False
            index = _position(self.constants.get(node.input[1]), len(items), node)
            if index is None:
                return False
            self.nodes.append(
                helper.make_node(
                    "Identity",
                    [self._materialize(items[index])],
                    node.output,
                    name=node.name,
                )
            )
        else:
            attrs = {a.name: a.i for a in node.attribute}
            if (
                not items
                or "axis" not in attrs
                or attrs.get("new_axis", 0) not in (0, 1)
            ):
                return False
            self.references += len(items)
            if self.references > _MAX_REFERENCES:
                return False
            axis = attrs["axis"]
            operands = [self._materialize(item) for item in items]
            if attrs.get("new_axis", 0):
                axes = [self._index(axis)] if self.version >= 13 else []
                for i, operand in enumerate(operands):
                    name = operands[i] = next(self.names)
                    lift = helper.make_node("Unsqueeze", [operand, *axes], [name])
                    if not axes:
                        lift.attribute.append(helper.make_attribute("axes", [axis]))
                    self.nodes.append(lift)
            self.nodes.append(
                helper.make_node(
                    "Concat", operands, node.output, name=node.name, axis=axis
                )
            )
        return True


def lower_sequences(
    graph: GraphProto, opsets: Mapping[str, int], split_totals: dict[str, int]
) -> bool:
    produced = {
        name
        for node in graph.node
        if node.op_type in _PRODUCERS and not normalize_domain(node.domain)
        for name in node.output
        if name
    }
    if not produced or any(entry.name in produced for entry in graph.output):
        return False
    version = opsets.get("", 0)
    used = set(graph_names(graph))
    names = (name for i in count() if (name := f"seq_{i}") not in used)
    plan = _Plan(
        version,
        tensor_types(graph),
        {t.name: t for t in graph.initializer},
        names,
        {entry.name for entry in graph.input},
    )
    for node in graph.node:
        if produced & outer_scope_names(node):
            return False
        if node.op_type in _PRODUCERS | _CONSUMERS and not normalize_domain(
            node.domain
        ):
            try:
                schema = defs.get_schema(node.op_type, version)
            except defs.SchemaError:
                return False
            if (
                schema.since_version != 11
                and not (
                    node.op_type == "SplitToSequence" and schema.since_version == 24
                )
                or not schema.min_input <= len(node.input) <= schema.max_input
                or any(
                    a.name not in schema.attributes
                    or a.type != schema.attributes[a.name].type
                    for a in node.attribute
                )
            ):
                return False
            if not plan.lower(node):
                return False
        elif any(name in produced for name in node.input):
            return False
        else:
            plan.nodes.append(node)
    for name, total in plan.split_totals.items():
        if split_totals.setdefault(name, total) != total:
            raise CompileError(f"Conflicting split totals for `{name}`.")
    del graph.node[:]
    graph.node.extend(plan.nodes)
    graph.initializer.extend(plan.tensors)
    return True
