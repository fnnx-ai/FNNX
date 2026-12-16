"""Static tensor storage and termination checks for ONNX Loop."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

from onnx import TensorProto
from onnx.numpy_helper import to_array

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import c_type
from fnnx.extras.compilers.c.onnx.emit import (
    INVALID_ARGUMENT_STATUS,
    UniqueNames,
    scalar_literal,
)
from fnnx.extras.compilers.c.onnx.folding import uniform_initializer
from fnnx.extras.compilers.c.onnx.kernels import TensorRef


@dataclass(frozen=True)
class LoopPlan:
    arguments: tuple[TensorRef, ...]
    results: tuple[TensorRef, ...]
    scratch: tuple[TensorRef, ...]
    referenced: set[str]
    before: list[str]
    after: list[str]


@dataclass(frozen=True)
class StatePlan(LoopPlan):
    finish: list[str]


def plan_states(
    sources: tuple[TensorRef, ...],
    states: tuple[TensorRef, ...],
    names: UniqueNames,
    prefix: str,
    constants: Mapping[str, TensorProto],
) -> StatePlan:
    """Hold all prior values until the body has produced all of its results."""
    if len(sources) != len(states):
        raise CompileError(
            "Expected an initial value and output for each carried state."
        )
    arguments, results, scratch = [], [], []
    referenced: set[str] = set()
    before, after, finish = [], [], []
    for source, out in zip(sources, states, strict=True):
        if source.shape != out.shape or source.elem_type != out.elem_type:
            raise CompileError("Carried state types and extents must be invariant.")
        temp = names.assign(f"{prefix}_loop_next_state", fallback="loop_buffer")
        alternate = TensorRef("next_state", out.elem_type, out.shape, temp)
        scratch.append(alternate)
        if not out.elem_count:
            arguments.append(out)
            results.append(alternate)
            continue
        referenced.update((out.expr, temp))
        if not out.shape:
            referenced.add(source.expr)
            before.append(f"{out.expr}[0] = {source.expr}[0];")
            after.append(f"{out.expr}[0] = {temp}[0];")
            arguments.append(out)
            results.append(alternate)
            continue

        # Seed the existing output in place when that avoids a repeated weight.
        # All subsequent writes alternate between the same two mutable buffers.
        value = constants.get(source.name)
        scalar = uniform_initializer(value) if value is not None else None
        initial = source.expr
        if scalar is not None and math.isfinite(fill := to_array(scalar).item()):
            index = names.assign(f"{prefix}_loop_seed", fallback="seed_index")
            before.append(
                f"for (size_t {index} = 0; {index} < {out.elem_count}u; ++{index}) "
                f"{out.expr}[{index}] = {scalar_literal(fill, out.elem_type)};"
            )
            initial = out.expr
        else:
            referenced.add(initial)

        dtype = c_type(out.elem_type)
        current = names.assign(f"{prefix}_loop_current", fallback="current_state")
        target = names.assign(f"{prefix}_loop_target", fallback="target_state")
        arguments.append(replace(out, expr=current))
        results.append(replace(alternate, expr=target))
        before.append(f"const {dtype}* {current} = {initial};")
        before.append(f"{dtype}* {target} = {temp};")
        after.append(f"{current} = {target};")
        after.append(f"{target} = ({target} == {temp}) ? {out.expr} : {temp};")
        finish.append(
            f"if ({current} != {out.expr}) memcpy({out.expr}, {current}, "
            f"{out.elem_count}u * sizeof(*{out.expr}));"
        )
    return StatePlan(
        tuple(arguments),
        tuple(results),
        tuple(scratch),
        referenced,
        before,
        after,
        finish,
    )


def _validate(
    inputs: tuple[TensorRef | None, ...], outputs: tuple[TensorRef, ...]
) -> int | None:
    if len(inputs) < 2 or len(outputs) < len(inputs) - 2:
        raise CompileError("Loop requires one output per carried state.")
    for ref, dtype in zip(
        inputs[:2], (TensorProto.INT64, TensorProto.BOOL), strict=True
    ):
        if ref is not None and (ref.shape or ref.elem_type != dtype):
            raise CompileError(
                "Loop takes a scalar int64 count and a scalar bool condition."
            )
    if not any(inputs[:2]):
        raise CompileError("Loop requires a trip count or an initial condition.")
    scans = outputs[len(inputs) - 2 :]
    if not scans:
        if inputs[0] is None:
            raise CompileError("Loop without scan outputs requires a trip count.")
        return None
    if any(not ref.shape for ref in scans) or len({ref.shape[0] for ref in scans}) != 1:
        raise CompileError("Loop scan outputs must share a leading iteration axis.")
    return scans[0].shape[0]


def plan_loop(
    inputs: tuple[TensorRef | None, ...],
    outputs: tuple[TensorRef, ...],
    names: UniqueNames,
    prefix: str,
    constants: Mapping[str, TensorProto],
) -> LoopPlan:
    length = _validate(inputs, outputs)
    limit, initial = inputs[:2]
    states = outputs[: len(inputs) - 2]
    sources = tuple(ref for ref in inputs[2:] if ref is not None)
    carried = plan_states(sources, states, names, prefix, constants)
    scratch: list[TensorRef] = []
    referenced = carried.referenced
    before = carried.before
    after = carried.after

    def temporary(name: str, dtype: int) -> TensorRef:
        symbol = names.assign(f"{prefix}_loop_{name}", fallback="loop_buffer")
        ref = TensorRef(name, dtype, (), symbol)
        scratch.append(ref)
        return ref

    counter = temporary("iteration", TensorProto.INT64)
    condition = temporary("condition", TensorProto.BOOL)
    next_condition = temporary("next_condition", TensorProto.BOOL)
    scratch.extend(carried.scratch)
    current = f"{counter.expr}[0]"
    active = f"{condition.expr}[0]"
    referenced.update((counter.expr, condition.expr))
    if limit is not None:
        referenced.add(limit.expr)
    if initial is not None:
        referenced.add(initial.expr)
    status = f"{prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
    before.append(f"{current} = 0;")
    start = f"{initial.expr}[0]" if initial is not None else "1u"
    before.append(f"{active} = {start};")
    test = active if limit is None else f"{active} && {current} < {limit.expr}[0]"
    before.append(f"while ({test}) {{")
    if length is not None:
        before.append(f"if ({current} >= {length}) {{ return {status}; }}")

    results = [next_condition, *carried.results]
    scans = outputs[len(states) :]
    for out in scans:
        row = replace(out, shape=out.shape[1:], length_expr=None)
        if out.elem_count:
            target = names.assign(f"{prefix}_loop_row", fallback="scan_row")
            referenced.add(out.expr)
            before.append(
                f"{c_type(out.elem_type)}* {target} = {out.expr} + "
                f"(size_t){current} * {row.elem_count}u;"
            )
            row = replace(row, expr=target)
        results.append(row)
    if initial is not None:
        referenced.add(next_condition.expr)
        after.append(f"{active} = {next_condition.expr}[0];")
    after.extend((f"++{current};", "}"))
    if length is not None and any(not out.length_expr for out in scans):
        after.append(f"if ({current} != {length}) {{ return {status}; }}")
    for out in scans:
        if out.length_expr:
            after.append(f"*{out.length_expr} = (size_t){current};")
    after.extend(carried.finish)
    return LoopPlan(
        (counter, condition, *carried.arguments),
        tuple(results),
        tuple(scratch),
        referenced,
        before,
        after,
    )
