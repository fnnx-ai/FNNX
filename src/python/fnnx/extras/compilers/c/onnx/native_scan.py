"""Plan Scan-9 and later as one recurrence over statically bounded tensor slices."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

from onnx import AttributeProto, GraphProto, NodeProto, defs

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import c_type, element_type_name
from fnnx.extras.compilers.c.onnx.emit import UniqueNames
from fnnx.extras.compilers.c.onnx.folding import free_names
from fnnx.extras.compilers.c.onnx.kernels import TensorRef
from fnnx.extras.compilers.c.onnx.loop import LoopPlan, StatePlan, plan_states


@dataclass(frozen=True)
class _Slice:
    tensor: TensorRef
    axis: int
    reverse: bool


def _slices(
    attrs: Mapping[str, AttributeProto],
    kind: str,
    refs: tuple[TensorRef, ...],
    opset: int,
) -> tuple[_Slice, ...]:
    def options(suffix: str) -> tuple[int, ...]:
        key = f"scan_{kind}_{suffix}"
        attr = attrs.get(key)
        if attr is None:
            return (0,) * len(refs)
        if attr.type != AttributeProto.INTS or len(attr.ints) != len(refs):
            raise CompileError(f"Scan requires one integer per {kind} in {key}.")
        return tuple(attr.ints)

    result = []
    for ref, axis, reverse in zip(
        refs, options("axes"), options("directions"), strict=True
    ):
        rank = len(ref.shape)
        if not -rank <= axis < rank or (opset < 11 and axis < 0):
            raise CompileError(f"Scan {kind} axis {axis} is invalid for rank {rank}.")
        if reverse not in (0, 1):
            raise CompileError(f"Scan {kind} directions must be zero or one.")
        result.append(_Slice(ref, axis % rank, bool(reverse)))
    return tuple(result)


def _layout(
    node: NodeProto,
    opset: int,
    inputs: tuple[TensorRef, ...],
    outputs: tuple[TensorRef, ...],
) -> tuple[GraphProto, int, int, tuple[_Slice, ...], tuple[_Slice, ...]]:
    if opset < 9:
        raise CompileError("Only bounded batched unrolling is supported for Scan-8.")
    schema = defs.get_schema("Scan", opset, "")
    if schema.since_version not in {9, 11, 16, 19, 21, 23, 24, 25}:
        raise CompileError(f"Unsupported Scan revision {schema.since_version}.")
    attrs = {a.name: a for a in node.attribute}
    if (
        len(attrs) != len(node.attribute)
        or attrs.keys() - schema.attributes.keys()
        or "body" not in attrs
        or attrs["body"].type != AttributeProto.GRAPH
        or "num_scan_inputs" not in attrs
        or attrs["num_scan_inputs"].type != AttributeProto.INT
    ):
        raise CompileError("Invalid Scan attributes.")
    body = attrs["body"].g
    states = len(inputs) - attrs["num_scan_inputs"].i
    if (
        not 0 <= states < len(inputs)
        or states > len(outputs)
        or not all(v.name for v in (*body.input, *body.output))
    ):
        raise CompileError(
            "Scan body arguments and results must match the node's signature."
        )
    definitions = [v.name for v in (*body.input, *body.initializer)]
    definitions.extend(name for op in body.node for name in op.output if name)
    if (
        len(set(node.output)) != len(node.output)
        or set(node.output).intersection(node.input)
        or set(node.output).intersection(free_names(body))
        or len(set(definitions)) != len(definitions)
    ):
        raise CompileError(
            "Scan requires unique definitions and cannot capture its own outputs."
        )
    allowed = schema.type_constraints[0].allowed_type_strs
    for ref in (*inputs, *outputs):
        if f"tensor({element_type_name(ref.elem_type).lower()})" not in allowed:
            raise CompileError(
                f"Unsupported Scan tensor type for {ref.name} at opset {opset}."
            )
    for initial, final in zip(inputs[:states], outputs[:states], strict=True):
        if initial.shape != final.shape or initial.elem_type != final.elem_type:
            raise CompileError("Scan state shapes and types must be invariant.")
    sources = _slices(attrs, "input", inputs[states:], opset)
    targets = _slices(attrs, "output", outputs[states:], opset)
    lengths = {s.tensor.shape[s.axis] for s in (*sources, *targets)}
    if len(lengths) != 1:
        raise CompileError("Scan inputs and outputs must have equal sequence lengths.")
    return body, states, lengths.pop(), sources, targets


def plan_scan(
    node: NodeProto,
    opset: int,
    inputs: tuple[TensorRef, ...],
    outputs: tuple[TensorRef, ...],
    names: UniqueNames,
    prefix: str,
    *,
    runtime_shapes: bool,
) -> tuple[GraphProto, LoopPlan]:
    graph, count, length, sources, targets = _layout(node, opset, inputs, outputs)
    # A single iteration reads only caller inputs and every frame is contiguous.
    single = length == 1 and not runtime_shapes
    states = (
        StatePlan(inputs[:count], outputs[:count], (), set(), [], [], [])
        if single
        else plan_states(inputs[:count], outputs[:count], names, prefix)
    )
    scratch = list(states.scratch)
    referenced = set(states.referenced)
    steps = names.assign(f"{prefix}_scan_steps", fallback="steps")
    index = names.assign(f"{prefix}_scan_index", fallback="index")
    # Empty frames can have an iteration count larger than the address space.
    counter = (
        "size_t"
        if any(s.tensor.elem_count for s in (*sources, *targets))
        else "uint64_t"
    )
    before = [
        *states.before,
        f"const {counter} {steps} = {length}u;",
        f"for ({counter} {index} = 0; {index} < {steps}; ++{index}) {{",
    ]
    after: list[str] = []

    def frame(spec: _Slice, write: bool) -> TensorRef:
        tensor, axis = spec.tensor, spec.axis
        shape = tensor.shape[:axis] + tensor.shape[axis + 1 :]
        if single:
            return replace(tensor, shape=shape)
        name = names.assign(f"{prefix}_scan_frame", fallback="frame")
        ref = TensorRef(tensor.name, tensor.elem_type, shape, name)
        position = f"({steps} - 1u - {index})" if spec.reverse else index
        referenced.add(tensor.expr)
        # Leading slices are already contiguous. Bind the body to caller storage.
        if axis == 0 or not tensor.elem_count:
            qualifier = "" if write else "const "
            base = tensor.expr
            if tensor.elem_count:
                base += f" + {position} * {ref.elem_count}u"
            before.extend(
                (
                    f"{qualifier}{c_type(tensor.elem_type)} *{name} = {base};",
                    f"(void){name};",
                )
            )
            return ref
        # A non-leading axis interleaves consecutive blocks of each frame.
        scratch.append(ref)
        referenced.add(name)
        rows = math.prod(tensor.shape[:axis])
        width = math.prod(tensor.shape[axis + 1 :])
        row = names.assign(f"{prefix}_scan_row", fallback="row")
        packed = f"{name} + {row} * {width}u"
        strided = f"{tensor.expr} + ({row} * {steps} + {position}) * {width}u"
        dest, src = (strided, packed) if write else (packed, strided)
        lines = after if write else before
        lines.extend(
            (
                f"for (size_t {row} = 0; {row} < {rows}u; ++{row}) {{",
                f"memcpy({dest}, {src}, {width}u * sizeof(*{name}));",
                "}",
            )
        )
        return ref

    arguments = (*states.arguments, *(frame(s, False) for s in sources))
    results = (*states.results, *(frame(s, True) for s in targets))
    after.extend((*states.after, "}", *states.finish))
    return graph, LoopPlan(
        arguments, results, tuple(scratch), referenced, before, after
    )
