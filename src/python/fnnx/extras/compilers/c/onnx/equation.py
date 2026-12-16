"""Einsum syntax shared by the loader and kernel indexing pass."""

import re

from fnnx.extras.compilers.c.errors import CompileError

# A term is letters with at most one `...` among them; numpy reads nothing else, and neither
# does this.
_TERM = re.compile(r"([a-zA-Z]*)(\.\.\.)?([a-zA-Z]*)")


def split_equation(label: str, value: str | bytes) -> tuple[str, list[str], str | None]:
    try:
        text = value.decode("ascii") if isinstance(value, bytes) else value
    except UnicodeDecodeError as error:
        raise CompileError(f"Node `{label}`: Einsum requires ASCII labels.") from error
    text = text.replace(" ", "")
    if not text:
        raise CompileError(
            f"Node `{label}`: its `equation` is empty, which ONNX's Einsum does "
            "not define."
        )
    parts = text.split("->")
    if len(parts) > 2:
        raise CompileError(
            f"Node `{label}`: the equation `{text}` states its output more than "
            "once; ONNX's Einsum writes `->` at most once."
        )
    inputs = parts[0].split(",")
    output = parts[1] if len(parts) == 2 else None
    if output is not None:
        _check_output(label, output, parts[0])
    return text, inputs, output


def _check_output(node: str, text: str, carried: str) -> None:
    head, _, tail = split_term(node, text)
    labels = (*head, *tail)
    for position, label in enumerate(labels):
        if label in labels[:position]:
            raise CompileError(
                f"Node `{node}`: the output term `{text}` names label `{label}` "
                "more than once; each axis of the result is one label."
            )
        if label not in carried:
            raise CompileError(
                f"Node `{node}`: the output term `{text}` names label `{label}`, "
                "which no operand's term carries."
            )


def split_term(label: str, text: str) -> tuple[tuple[str, ...], bool, tuple[str, ...]]:
    """One term as the labels before its ellipsis, whether it has one, and the ones after."""
    match = _TERM.fullmatch(text)
    if match is None:
        raise CompileError(
            f"Node `{label}`: `{text}` is not a term ONNX's Einsum defines: a term "
            "is written as letters, with at most one `...` among them."
        )
    head, ellipsis, tail = match.groups()
    return tuple(head), ellipsis is not None, tuple(tail)
