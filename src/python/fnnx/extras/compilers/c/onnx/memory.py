"""Static allocation for sequential ONNX kernels and pipeline calls."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from itertools import count

from fnnx.extras.compilers.c.onnx.codegen import IndexTable, Program, StaticBuffer


@dataclass
class _Slot:
    buffer: StaticBuffer
    last_use: int
    symbols: list[str]


def _aliases(program: Program) -> dict[str, str]:
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    for step, uses in enumerate(program.buffer_uses):
        for symbol in uses:
            first.setdefault(symbol, step)
            last[symbol] = step

    # Private kernel workspaces have no tensor lifetime and stay separate.
    buffers = [b for b in program.scratch if b.symbol in first]
    slots: list[_Slot] = []
    for buffer in sorted(buffers, key=lambda b: first[b.symbol]):
        available = (
            slot
            for slot in slots
            if slot.last_use < first[buffer.symbol]
            and slot.buffer.elem_type == buffer.elem_type
        )
        count = buffer.declared_count
        # Prefer the smallest fit, otherwise grow the largest free array.
        best = min(
            available,
            key=lambda s: (
                s.buffer.declared_count < count,
                abs(s.buffer.declared_count - count),
            ),
            default=None,
        )
        if best is None:
            slots.append(_Slot(buffer, last[buffer.symbol], [buffer.symbol]))
        else:
            best.last_use = last[buffer.symbol]
            best.symbols.append(buffer.symbol)
            if count > best.buffer.declared_count:
                best.buffer = buffer

    return {
        symbol: slot.buffer.symbol
        for slot in slots
        for symbol in slot.symbols
        if symbol != slot.buffer.symbol
    }


_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|\b[A-Za-z_]\w*\b')


def plan_memory(program: Program) -> Program:
    """Bind disjoint tensor lifetimes to one typed C array of maximum capacity."""
    aliases = _aliases(program)
    if not aliases:
        return program

    def remap(body: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            _TOKEN.sub(lambda m: aliases.get(m[0], m[0]), statement)
            for statement in body
        )

    return replace(
        program,
        scratch=tuple(b for b in program.scratch if b.symbol not in aliases),
        body=remap(program.body),
        nodes=tuple(replace(node, body=remap(node.body)) for node in program.nodes),
        buffer_uses=(),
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
