"""Static allocation for sequential ONNX kernels and pipeline calls."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from fnnx.extras.compilers.c.onnx.codegen import Program, StaticBuffer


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
