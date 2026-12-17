"""Check workspace placement against the lowering's use and kernel contracts."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from itertools import accumulate

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.codegen import NodeEntry, Program, StaticBuffer
from fnnx.extras.compilers.c.onnx.dtypes import element_size


_OFFSET = re.compile(r"\(([A-Za-z_]\w*) \+ ([1-9][0-9]{0,19})u\)")
_WORDS = re.compile(r'("(?:[^"\\]|\\.)*"|\b[A-Za-z_]\w*\b)')


def _storage(buffers: tuple[StaticBuffer, ...]) -> dict[str, StaticBuffer]:
    result = {}
    for buffer in buffers:
        if (
            buffer.symbol in result
            or buffer.tensor is not None
            or any(axis < 0 for axis in buffer.shape)
        ):
            raise CompileError(f"Invalid workspace declaration for `{buffer.symbol}`.")
        result[buffer.symbol] = buffer
    return result


def _check_rewrites(
    original: Program, planned: Program, aliases: dict[str, str]
) -> None:
    if (
        original.prefix != planned.prefix
        or original.functions != planned.functions
        or original.runtime_dims != planned.runtime_dims
        or tuple(n.symbol for n in original.nodes)
        != tuple(n.symbol for n in planned.nodes)
    ):
        raise CompileError("Workspace planning changed the program interface.")
    sources: tuple[Program | NodeEntry, ...] = (original, *original.nodes)
    targets: tuple[Program | NodeEntry, ...] = (planned, *planned.nodes)
    for before, after in zip(sources, targets, strict=True):
        if (
            before.inputs != after.inputs
            or before.outputs != after.outputs
            or len(before.body) != len(after.body)
        ):
            raise CompileError("Workspace planning changed the entrypoint layout.")
        for source, target in zip(before.body, after.body, strict=True):
            expected = source
            if aliases:
                words = _WORDS.split(source)
                expected = "".join(aliases.get(word, word) for word in words)
            if target != expected:
                raise CompileError("Workspace references disagree with the alias plan.")


class _Counts:
    """Fenwick tree for the active range endpoints at compressed addresses."""

    def __init__(self, size: int) -> None:
        self.tree: list[int] = [0] * (size + 1)

    def update(self, i: int, delta: int) -> None:
        while i < len(self.tree):
            self.tree[i] += delta
            i += i & -i

    def through(self, i: int) -> int:
        count = 0
        while i:
            count += self.tree[i]
            i -= i & -i
        return count


def _check_ranges(events: list[tuple[int, int, int, int, str]]) -> None:
    if len(events) <= 2:
        return
    addresses = sorted({x for _, _, lo, hi, _ in events for x in (lo, hi)})
    rank = {address: i for i, address in enumerate(addresses, 1)}
    starts, ends = _Counts(len(rank)), _Counts(len(rank))
    # Retire before inserting at the same tick. The active intervals meeting
    # [lo, hi) are those starting before hi, less those ending by lo.
    for tick, delta, lo, hi, symbol in sorted(events):
        if delta > 0 and starts.through(rank[hi] - 1) != ends.through(rank[lo]):
            raise CompileError(f"Workspace overlap at step {tick} for `{symbol}`.")
        starts.update(rank[lo], delta)
        ends.update(rank[hi], delta)


def _lifetimes(program: Program) -> dict[str, tuple[int, int]]:
    uses = program.buffer_uses
    for pin in program.pins:
        if not (
            0 <= pin.begin < pin.end < len(uses)
            and set(pin.symbols) <= set(uses[pin.begin]) & set(uses[pin.end])
        ):
            raise CompileError("Missing workspace pin across a loop or pipeline call.")
    intervals: dict[str, tuple[int, int]] = {}
    for step, refs in enumerate(uses):
        for ref in refs:
            start, _ = intervals.get(ref, (step, step))
            intervals[ref] = start, step
    return intervals


def _positions(
    required: dict[str, StaticBuffer],
    fields: dict[str, StaticBuffer],
    aliases: dict[str, str],
    intervals: dict[str, tuple[int, int]],
) -> dict[str, tuple[str, int]]:
    positions = {}
    for name, buffer in required.items():
        ref = aliases.get(name, name)
        match = _OFFSET.fullmatch(ref)
        root, offset = (match[1], int(match[2])) if match else (ref, 0)
        field = fields.get(root)
        if (
            field is None
            or buffer.elem_type != field.elem_type
            or offset + buffer.declared_count > field.declared_count
            or (name in aliases and (name not in intervals or root not in intervals))
        ):
            raise CompileError(f"Invalid workspace placement for `{name}`: `{ref}`.")
        positions[name] = root, offset
    return positions


def _handoffs(
    original: Program,
    required: dict[str, StaticBuffer],
    intervals: dict[str, tuple[int, int]],
    positions: dict[str, tuple[str, int]],
) -> tuple[set[str], set[str]]:
    handoffs: set[str] = set()
    eligible: set[str] = set()
    for source, target in original.inplace_pairs:
        if (
            source not in required
            or target not in required
            or source not in intervals
            or target not in intervals
        ):
            continue
        a, b = required[source], required[target]
        start, end = intervals[source]
        if (
            start < end == intervals[target][0]
            and not a.call_local
            and not b.call_local
            and a.shape == b.shape
            and a.elem_type == b.elem_type != TensorProto.STRING
        ):
            eligible.add(target)
            if positions[source] == positions[target]:
                handoffs.add(source)
    return handoffs, eligible


def verify_plan(
    original: Program, planned: Program
) -> dict[str, int | float | str | None]:
    """Independently sweep half-open storage ranges over inclusive use intervals.

    The verifier trusts the compiler's schedule, shape bounds and kernel
    permissions. Unscheduled storage stays private for the entire invocation.
    """
    required = _storage(original.scratch)
    fields = _storage(planned.scratch)
    aliases = dict(planned.storage_aliases)
    if (
        len(aliases) != len(planned.storage_aliases)
        or fields.keys() & aliases.keys()
        or fields.keys() | aliases.keys() != required.keys()
    ):
        raise CompileError("Workspace plan must place each buffer exactly once.")

    intervals = _lifetimes(original)
    positions = _positions(required, fields, aliases, intervals)
    handoffs, eligible = _handoffs(original, required, intervals, positions)
    pressure: dict[int, Counter[int]] = defaultdict(Counter)
    activity: dict[str, list[tuple[int, int, int, int, str]]] = defaultdict(list)
    for name, buffer in required.items():
        root, lo = positions[name]
        hi = lo + buffer.declared_count
        first, last = intervals.get(name, (0, len(original.buffer_uses)))
        # An authorized exact-range handoff lets the destination account for
        # the shared bytes at this call; all other operands must coexist.
        stop = last + 1 - int(name in handoffs)
        activity[root].extend(((first, 1, lo, hi, name), (stop, -1, lo, hi, name)))

        # Optimistically credit every eligible destination, even if the
        # allocator declined it. The typed arena cannot share across dtypes.
        size = buffer.declared_count * element_size(buffer.elem_type)
        changes = pressure[buffer.elem_type]
        changes[first + int(name in eligible)] += size
        changes[last + 1] -= size

    for events in activity.values():
        _check_ranges(events)
    _check_rewrites(original, planned, aliases)
    lower = sum(
        max(accumulate(changes[t] for t in sorted(changes)))
        for changes in pressure.values()
    )
    payload = sum(b.declared_count * element_size(b.elem_type) for b in fields.values())
    return {
        "scope": "declared_schedule",
        "dedicated_buffers": len(required.keys() - intervals.keys()),
        "pinned_ranges": len(original.pins),
        "inplace_handoffs": len(handoffs),
        "typed_payload_lower_bound_bytes": lower,
        "above_lower_bound_bytes": payload - lower,
        "lower_bound_to_payload_ratio": lower / payload if payload else None,
    }
