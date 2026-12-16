"""Static tensor storage and termination checks for ONNX Loop."""

from __future__ import annotations

from dataclasses import dataclass

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.emit import INVALID_ARGUMENT_STATUS, UniqueNames
from fnnx.extras.compilers.c.onnx.kernels import TensorRef


@dataclass(frozen=True)
class LoopPlan:
    arguments: tuple[TensorRef, ...]
    results: tuple[TensorRef, ...]
    scratch: tuple[TensorRef, ...]
    referenced: set[str]
    before: list[str]
    after: list[str]


def _validate(
    inputs: tuple[TensorRef | None, ...], outputs: tuple[TensorRef, ...]
) -> int | None:
    for ref, dtype in zip(
        inputs[:2], (TensorProto.INT64, TensorProto.BOOL), strict=True
    ):
        if ref is not None and (ref.shape or ref.elem_type != dtype):
            raise CompileError(
                "Loop takes a scalar int64 count and a scalar bool condition."
            )
    if not any(inputs[:2]):
        raise CompileError("Loop requires a trip count or an initial condition.")
    for value, result in zip(inputs[2:], outputs[: len(inputs) - 2], strict=True):
        if (
            value is None
            or value.shape != result.shape
            or value.elem_type != result.elem_type
        ):
            raise CompileError("Loop state types and extents must be invariant.")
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
) -> LoopPlan:
    length = _validate(inputs, outputs)
    limit, initial = inputs[:2]
    states = outputs[: len(inputs) - 2]
    scratch: list[TensorRef] = []
    referenced: set[str] = set()
    before: list[str] = []
    after: list[str] = []

    def temporary(name: str, dtype: int, shape: tuple[int, ...] = ()) -> TensorRef:
        symbol = names.assign(f"{prefix}_loop_{name}", fallback="loop_buffer")
        ref = TensorRef(name, dtype, shape, symbol)
        scratch.append(ref)
        return ref

    counter = temporary("iteration", TensorProto.INT64)
    condition = temporary("condition", TensorProto.BOOL)
    next_condition = temporary("next_condition", TensorProto.BOOL)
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
    for source, state in zip(inputs[2:], states, strict=True):
        assert source is not None
        if state.elem_count:
            referenced.update((source.expr, state.expr))
            before.append(
                f"memcpy({state.expr}, {source.expr}, {state.elem_count}u * sizeof(*{state.expr}));"
            )
    test = active if limit is None else f"{active} && {current} < {limit.expr}[0]"
    before.append(f"while ({test}) {{")
    if length is not None:
        before.append(f"if ({current} >= {length}) {{ return {status}; }}")

    # Publish all states together only after the body has finished reading
    # their previous values. The same row buffers serve every iteration.
    results = [next_condition]
    for i, out in enumerate(outputs):
        scan = i >= len(states)
        shape = out.shape[1:] if scan else out.shape
        row = temporary("row" if scan else "next_state", out.elem_type, shape)
        results.append(row)
        if not row.elem_count or (scan and length == 0):
            continue
        referenced.update((out.expr, row.expr))
        target = out.expr
        if scan:
            target += f" + (size_t){current} * {row.elem_count}u"
        after.append(
            f"memcpy({target}, {row.expr}, {row.elem_count}u * sizeof(*{out.expr}));"
        )
    if initial is not None:
        referenced.add(next_condition.expr)
        after.append(f"{active} = {next_condition.expr}[0];")
    after.extend((f"++{current};", "}"))
    if length is not None:
        after.append(f"if ({current} != {length}) {{ return {status}; }}")
    return LoopPlan(
        (counter, condition, *states),
        tuple(results),
        tuple(scratch),
        referenced,
        before,
        after,
    )
