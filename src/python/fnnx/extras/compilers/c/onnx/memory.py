"""Static allocation for sequential ONNX kernels and pipeline calls."""

from __future__ import annotations

import re
from bisect import bisect_left, insort
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from itertools import count

from fnnx.extras.compilers.c.onnx.codegen import IndexTable, Program, StaticBuffer


@dataclass
class _Slot:
    buffer: StaticBuffer
    symbols: list[str]


def _slots(
    buffers: list[StaticBuffer], first: dict[str, int], last: dict[str, int]
) -> list[_Slot]:
    slots: list[_Slot] = []
    busy: list[tuple[int, int]] = []
    free: list[tuple[int, int]] = []
    for buffer in buffers:
        while busy and busy[0][0] < first[buffer.symbol]:
            _, index = heappop(busy)
            insort(free, (slots[index].buffer.declared_count, index))
        if not free:
            index = len(slots)
            slots.append(_Slot(buffer, []))
        else:
            # Prefer the smallest fit, otherwise grow the largest free array.
            # Equal sizes keep the earliest slot, as in the original linear scan.
            pos = bisect_left(free, (buffer.declared_count, 0))
            if pos == len(free):
                pos = bisect_left(free, (free[-1][0], 0))
                slots[free[pos][1]].buffer = buffer
            _, index = free.pop(pos)
        slots[index].symbols.append(buffer.symbol)
        heappush(busy, (last[buffer.symbol], index))
    return slots


# Bound planning work and conflict storage on unusually wide graphs. Whole-buffer
# reuse is still safe if the interval overlap graph would be too dense.
_MAX_EDGES_PER_BUFFER = 32


def _conflicts(
    buffers: list[StaticBuffer], first: dict[str, int], last: dict[str, int]
) -> dict[str, list[str]] | None:
    active: dict[str, int] = {}
    overlaps: dict[str, list[str]] = {}
    budget = len(buffers) * _MAX_EDGES_PER_BUFFER
    for buffer in buffers:
        symbol = buffer.symbol
        # The endpoints are inclusive: all operands of one call coexist.
        active = {s: end for s, end in active.items() if end >= first[symbol]}
        budget -= len(active)
        if budget < 0:
            return None
        overlaps[symbol] = list(active)
        for other in active:
            overlaps[other].append(symbol)
        active[symbol] = last[symbol]
    return overlaps


def _pack(
    buffers: list[StaticBuffer],
    first: dict[str, int],
    last: dict[str, int],
    slots: list[_Slot],
) -> tuple[StaticBuffer, dict[str, str]] | None:
    """Place larger arrays first, in gaps between their already placed neighbors."""
    if len(slots) < 2 or len({b.declared_count for b in buffers}) == 1:
        return None
    overlaps = _conflicts(buffers, first, last)
    if overlaps is None:
        return None
    limit = sum(slot.buffer.declared_count for slot in slots)
    placed: dict[str, tuple[int, int]] = {}
    capacity = 0
    by_size = sorted(buffers, key=lambda b: b.declared_count, reverse=True)
    root = by_size[0]
    aliases = {}
    for buffer in by_size:
        offset = 0
        size = buffer.declared_count
        occupied = (placed[s] for s in overlaps[buffer.symbol] if s in placed)
        for start, end in sorted(occupied):
            if offset + size <= start:
                break
            offset = max(offset, end)
        capacity = max(capacity, offset + size)
        if capacity >= limit:
            return None
        placed[buffer.symbol] = (offset, offset + size)
        if buffer is not root:
            aliases[buffer.symbol] = (
                f"({root.symbol} + {offset}u)" if offset else root.symbol
            )
    return replace(root, name="packed arena", shape=(capacity,)), aliases


def _place(
    buffers: list[StaticBuffer], first: dict[str, int], last: dict[str, int]
) -> tuple[int, StaticBuffer | None, dict[str, str]]:
    slots = _slots(buffers, first, last)
    packed = _pack(buffers, first, last, slots)
    if packed is not None:
        arena, aliases = packed
        return arena.declared_count, arena, aliases
    aliases = {
        symbol: slot.buffer.symbol
        for slot in slots
        for symbol in slot.symbols
        if symbol != slot.buffer.symbol
    }
    return sum(s.buffer.declared_count for s in slots), None, aliases


def _layout(
    buffers: list[StaticBuffer], first: dict[str, int], last: dict[str, int]
) -> tuple[int, StaticBuffer | None, dict[str, str]]:
    combined = _place(buffers, first, last)
    work = sum(b.declared_count for b in buffers if b.call_local)
    if work:
        # A shared workspace spans all its calls. Its conservative lifetime can
        # worsen placement, so retain the tensor-only plan unless RAM decreases.
        tensors = [b for b in buffers if not b.call_local]
        size, arena, ranges = _place(tensors, first, last)
        if size + work <= combined[0]:
            return size + work, arena, ranges
    return combined


def _coalesce(
    program: Program, first: dict[str, int], last: dict[str, int]
) -> tuple[dict[str, str], dict[str, int]]:
    """Join whole lifetimes before packing: partial overlap is never safe in place."""
    scratch = {
        b.symbol: b for b in program.scratch if b.symbol in first and not b.call_local
    }
    roots: dict[str, str] = {}
    extended = last.copy()
    for source, target in program.inplace_pairs:
        if source not in scratch or target not in scratch or target in roots:
            continue
        left, right = scratch[source], scratch[target]
        if (
            first[source] < last[source] == first[target]
            and left.elem_type == right.elem_type
            and left.shape == right.shape
        ):
            root = roots[target] = roots.get(source, source)
            extended[root] = last[target]
    return roots, extended


_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|\b[A-Za-z_]\w*\b')


def plan_memory(program: Program) -> Program:
    """Reuse whole arrays or contiguous ranges in a typed arena, whichever is smaller."""
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    for step, uses in enumerate(program.buffer_uses):
        for symbol in uses:
            first.setdefault(symbol, step)
            last[symbol] = step

    # Private kernel workspaces have no tensor lifetime and stay separate.
    groups: dict[int, list[StaticBuffer]] = {}
    for buffer in program.scratch:
        if buffer.symbol in first:
            groups.setdefault(buffer.elem_type, []).append(buffer)
    aliases: dict[str, str] = {}
    arenas: dict[str, StaticBuffer] = {}
    roots, extended = _coalesce(program, first, last)
    for buffers in groups.values():
        buffers.sort(key=lambda b: first[b.symbol])
        capacity, arena, ranges = _layout(buffers, first, last)
        merged = [b for b in buffers if b.symbol not in roots]
        if len(merged) < len(buffers):
            # Joining intervals can change the greedy placement of other tensors.
            # Keep the original plan unless in-place reuse saves memory.
            size, shared, offsets = _layout(merged, first, extended)
            if size < capacity:
                arena, ranges = shared, offsets
                for buffer in buffers:
                    if buffer.symbol in roots:
                        root = roots[buffer.symbol]
                        ranges[buffer.symbol] = offsets.get(root, root)
        if arena is not None:
            arenas[arena.symbol] = arena
        aliases.update(ranges)
    if not aliases:
        return program

    def remap(body: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            _TOKEN.sub(lambda m: aliases.get(m[0], m[0]), statement)
            for statement in body
        )

    return replace(
        program,
        scratch=tuple(
            arenas.get(b.symbol, b) for b in program.scratch if b.symbol not in aliases
        ),
        body=remap(program.body),
        nodes=tuple(replace(node, body=remap(node.body)) for node in program.nodes),
        buffer_uses=(),
        inplace_pairs=(),
    )


# Leave small functions alone so the C compiler can fold cheap constants.
# Some C99 toolchains reserve a separate frame slot for every compound literal,
# even when each call has its own block. 64 index words cost 256 B on ILP32.
_INLINE_INDEX_WORDS = 64
_INDEX_LITERAL = re.compile(
    r'"(?:[^"\\]|\\.)*"|/\*.*?\*/|'
    r"\(const (size_t|ptrdiff_t)\[\]\)\{(-?[0-9]+u?(?:, -?[0-9]+u?)*)\}",
    re.DOTALL,
)


def share_index_tables(program: Program) -> Program:
    """Pool numeric shape and stride literals after runtime shapes are specialized."""
    bodies = (program.body, *(node.body for node in program.nodes))
    eligible = [
        sum(
            match[2].count(",") + 1
            for line in body
            for match in _INDEX_LITERAL.finditer(line)
            if match[1]
        )
        > _INLINE_INDEX_WORDS
        for body in bodies
    ]
    if not any(eligible):
        return program

    taken = {
        token for body in bodies for line in body for token in _TOKEN.findall(line)
    }
    taken.update(label.symbol for label in program.labels)
    taken.update(dim.c_name for dim in program.runtime_dims)
    symbols = (f"{program.prefix}_indices_{i}" for i in count())
    tables: dict[str, IndexTable] = {}

    def reference(match: re.Match[str]) -> str:
        if not match[1]:
            return match[0]
        if match[0] not in tables:
            symbol = next(name for name in symbols if name not in taken)
            tables[match[0]] = IndexTable(symbol, match[1], tuple(match[2].split(", ")))
        return tables[match[0]].symbol

    def rewrite(body: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_INDEX_LITERAL.sub(reference, line) for line in body)

    body = rewrite(program.body) if eligible[0] else program.body
    nodes = tuple(
        replace(node, body=rewrite(node.body)) if pool else node
        for node, pool in zip(program.nodes, eligible[1:], strict=True)
    )
    return replace(program, body=body, nodes=nodes, index_tables=tuple(tables.values()))
