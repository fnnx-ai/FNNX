"""A subset of RE2 compiled to a Thompson automaton for RegexFullMatch."""

from __future__ import annotations

import re
from dataclasses import dataclass
from string import Template

import numpy as np
from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    ScratchBuffer,
    constant_data,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.axes import (
    checked_call,
    kernel_name,
    verify_shape,
)

_Ranges = tuple[tuple[int, int], ...]
_CLASSES: dict[str, _Ranges] = {
    "d": ((48, 57),),
    "w": ((48, 57), (65, 90), (95, 95), (97, 122)),
    "s": ((9, 10), (12, 13), (32, 32)),
}
_ESCAPES = {"a": 7, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13}
_REPEAT = re.compile(r"\{(0|[1-9][0-9]{0,3})(,(0|[1-9][0-9]{0,3})?)?\}")
_LIMIT = 4096
_MAX_RUNE = 0x10FFFF


def _complement(ranges: _Ranges) -> _Ranges:
    result = []
    first = 0
    for low, high in sorted(ranges):
        if low > first:
            result.append((first, low - 1))
        first = max(first, high + 1)
    if first <= _MAX_RUNE:
        result.append((first, _MAX_RUNE))
    return tuple(result)


@dataclass(frozen=True)
class _Expression:
    op: str
    children: tuple[_Expression, ...] = ()
    ranges: _Ranges = ()
    minimum: int = 0
    maximum: int | None = None


class _Parser:
    def __init__(self, pattern: str) -> None:
        self.pattern = pattern
        self.i = 0

    def _peek(self) -> str:
        return self.pattern[self.i : self.i + 1]

    def _eat(self, text: str) -> bool:
        if not self.pattern.startswith(text, self.i):
            return False
        self.i += len(text)
        return True

    def _character(self) -> _Ranges:
        ch = self._peek()
        if not ch or ch == "[":
            raise ValueError("invalid or unsupported character class")
        self.i += 1
        if ch != "\\":
            return ((ord(ch), ord(ch)),)
        key = self._peek()
        self.i += 1
        if key in _CLASSES:
            return _CLASSES[key]
        if key in {"D", "S", "W"}:
            return _complement(_CLASSES[key.lower()])
        if key in _ESCAPES:
            value = _ESCAPES[key]
        elif key and key.isascii() and not key.isalnum():
            value = ord(key)
        else:
            raise ValueError("unsupported escape")
        return ((value, value),)

    def _class(self) -> _Ranges:
        negate = self._eat("^")
        ranges: list[tuple[int, int]] = []
        while not self._eat("]"):
            item = self._character()
            if self._peek() == "-" and not self.pattern.startswith("-]", self.i):
                self.i += 1
                last = self._character()
                low, high = item[0][0], last[0][0]
                if item != ((low, low),) or last != ((high, high),) or low > high:
                    raise ValueError("invalid character range")
                item = ((low, high),)
            ranges.extend(item)
        if not ranges:
            raise ValueError("empty character class")
        return _complement(tuple(ranges)) if negate else tuple(ranges)

    def _atom(self, depth: int) -> _Expression:
        if self._eat("("):
            self._eat("?:")
            return self.parse(depth + 1)
        if self._eat("["):
            return _Expression("class", ranges=self._class())
        if self._eat("."):
            return _Expression("class", ranges=_complement(((10, 10),)))
        for anchor in ("^", "$", r"\b", r"\B"):
            if self._eat(anchor):
                return _Expression(anchor)
        if self._peek() in "*+?{}":
            raise ValueError("unexpected repetition")
        return _Expression("class", ranges=self._character())

    def _quantified(self, depth: int) -> _Expression:
        atom = self._atom(depth)
        maximum: int | None
        if self._eat("*"):
            minimum, maximum = 0, None
        elif self._eat("+"):
            minimum, maximum = 1, None
        elif self._eat("?"):
            minimum, maximum = 0, 1
        elif match := _REPEAT.match(self.pattern, self.i):
            self.i = match.end()
            minimum = int(match[1])
            maximum = (
                minimum if match[2] is None else int(match[3]) if match[3] else None
            )
            if minimum > 1000 or (
                maximum is not None and not minimum <= maximum <= 1000
            ):
                raise ValueError("invalid repetition count")
        else:
            return atom
        self._eat("?")  # Greediness cannot change full-match acceptance.
        return _Expression("repeat", (atom,), minimum=minimum, maximum=maximum)

    def parse(self, depth: int = 0) -> _Expression:
        if depth > 64 or len(self.pattern) > _LIMIT:
            raise ValueError("pattern exceeds compiler budget")
        choices = []
        while True:
            sequence = []
            while self._peek() not in ("", ")", "|"):
                sequence.append(self._quantified(depth))
            choices.append(_Expression("sequence", tuple(sequence)))
            if not self._eat("|"):
                break
        if (depth and not self._eat(")")) or (not depth and self._peek()):
            raise ValueError("unbalanced parentheses")
        return _Expression("choice", tuple(choices))


# Each instruction is (low code point, high code point, successor) or an
# epsilon transition (assertion/split above the Unicode range, target, target).
_SPLIT = _MAX_RUNE + 1
_ANCHORS = {key: _SPLIT + i for i, key in enumerate(("^", "$", r"\b", r"\B"), 1)}


class _Automaton:
    def __init__(self) -> None:
        self.states: list[tuple[int, int, int]] = [(0, 0, 0)]  # State zero accepts.
        self.budget = _LIMIT * 4

    def _state(self, op: int, x: int, y: int = 0) -> int:
        if len(self.states) >= _LIMIT:
            raise ValueError("pattern exceeds state budget")
        self.states.append((op, x, y))
        return len(self.states) - 1

    def emit(self, expr: _Expression, successor: int = 0) -> int:
        # Count expansions too: a deeply repeated empty group emits no states.
        self.budget -= 1
        if self.budget < 0:
            raise ValueError("pattern exceeds expansion budget")
        if expr.op in _ANCHORS:
            return self._state(_ANCHORS[expr.op], successor)
        if expr.op == "sequence":
            for child in reversed(expr.children):
                successor = self.emit(child, successor)
            return successor
        if expr.op == "repeat":
            child = expr.children[0]
            if expr.maximum is None:
                loop = self._state(_SPLIT, successor)
                body = self.emit(child, loop)
                self.states[loop] = (_SPLIT, successor, body)
                successor = loop
            else:
                for _ in range(expr.maximum - expr.minimum):
                    successor = self._state(
                        _SPLIT, successor, self.emit(child, successor)
                    )
            for _ in range(expr.minimum):
                successor = self.emit(child, successor)
            return successor
        if expr.op == "choice":
            options = [self.emit(child, successor) for child in expr.children]
        else:
            options = [self._state(low, high, successor) for low, high in expr.ranges]
            if not options:
                # The complement of a class covering all code points cannot match.
                return self._state(1, 0, successor)
        first = options[0]
        for option in options[1:]:
            first = self._state(_SPLIT, first, option)
        return first


_MATCH = Template("""\
static int $name(uint8_t* out, const fnnx_string_view* x, size_t count,
                 const uint32_t* code, size_t states, uint16_t start,
                 uint16_t* stack, uint8_t* active)
{
    size_t i;
    for (i = 0; i < count; ++i) {
        size_t pos = 0;
        int previous_word = 0;
        uint8_t *current = active, *next = active + states;
        memset(current, 0, states);
        current[start] = 1;
        for (;;) {
            size_t j, top = 0;
            int first = pos == 0, end = pos == x[i].length, word;
            uint32_t rune = 0;
            uint8_t* swap;
            if (!end) {
                unsigned char lead = x[i].data[pos++];
                if (lead < 128) {
                    rune = lead;
                } else {
                    size_t more = lead < 224 ? 1 : lead < 240 ? 2 : 3;
                    uint32_t minimum = more == 1 ? 128 : more == 2 ? 2048 : 65536;
                    if (lead < 194 || lead > 244 || more > x[i].length - pos) return 1;
                    rune = lead & (63u >> more);
                    while (more) {
                        unsigned char tail = x[i].data[pos++];
                        if ((tail & 192u) != 128u) return 1;
                        rune = (rune << 6) | (tail & 63u);
                        --more;
                    }
                    if (rune < minimum || (rune >= 0xd800 && rune <= 0xdfff)
                        || rune > 0x10ffff) return 1;
                }
            }
            word = (rune >= 48 && rune <= 57) || (rune >= 65 && rune <= 90)
                   || (rune >= 97 && rune <= 122) || rune == 95;
            memset(next, 0, states);
            for (j = 1; j < states; ++j) {
                if (current[j]) stack[top++] = (uint16_t)j;
            }
            /* Add each reachable state once, even in a cycle of empty matches. */
            while (top) {
                const uint32_t* op = code + 3u * stack[--top];
                uint32_t a = op[1], b = op[2];
                if (op[0] < $split) {
                    if (!end && op[0] <= rune && rune <= a) next[b] = 1;
                    continue;
                }
                if (op[0] == $split && !current[b]) {
                    current[b] = 1;
                    if (b) stack[top++] = (uint16_t)b;
                }
                if (!current[a] && (op[0] == $split || (op[0] == $begin && first)
                    || (op[0] == $end && end) || (op[0] == $boundary && word != previous_word)
                    || (op[0] == $nonboundary && word == previous_word))) {
                    current[a] = 1;
                    if (a) stack[top++] = (uint16_t)a;
                }
            }
            if (end) break;
            previous_word = word;
            swap = current;
            current = next;
            next = swap;
        }
        out[i] = current[0];
    }
    return 0;
}""")


def _regex_full_match(context: NodeContext) -> NodeEmission:
    source = context.require_input(0)
    result = context.require_output(0)
    if source.elem_type != TensorProto.STRING or result.elem_type != TensorProto.BOOL:
        raise CompileError(f"Node `{context.label}`: invalid RegexFullMatch tensors.")
    verify_shape(context, result, source.shape)
    machine = _Automaton()
    try:
        start = machine.emit(_Parser(context.string_attribute("pattern")).parse())
    except ValueError as exc:
        raise CompileError(f"Node `{context.label}`: RegexFullMatch {exc}.") from exc
    table, code = constant_data(context, "code", np.array(machine.states, np.uint32))
    size = len(machine.states)
    name = kernel_name(context)
    stack, active = f"{name}_stack", f"{name}_active"
    definition = _MATCH.substitute(
        name=name,
        split=_SPLIT,
        begin=_ANCHORS["^"],
        end=_ANCHORS["$"],
        boundary=_ANCHORS[r"\b"],
        nonboundary=_ANCHORS[r"\B"],
    )
    args = [
        result.expr,
        source.expr,
        str(source.elem_count),
        code,
        str(size),
        str(start),
        stack,
        active,
    ]
    return NodeEmission(
        (CFunction(name, definition),),
        (checked_call(context, name, args),),
        scratch=(
            ScratchBuffer(stack, TensorProto.UINT16, size),
            ScratchBuffer(active, TensorProto.UINT8, 2 * size),
        ),
        constants=(table,),
    )


register_kernel("", "RegexFullMatch", (20,), _regex_full_match)
