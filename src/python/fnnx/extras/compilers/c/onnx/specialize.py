"""Compile bounded dimensions and verify every binding against its static program.

A few builds determine candidate axis expressions. Each combination in the declared
range must agree on shapes, storage and constants, and the emitted calls must fit
exactly. A singleton axis can select a different kernel, so it has its own code path.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from textwrap import indent

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.codegen import (
    IOTensor,
    NodeEntry,
    Program,
    StaticBuffer,
)
from fnnx.extras.compilers.c.onnx.runtime_dims import RuntimeDim, ShapeTerm

Builder = Callable[[Mapping[str, int]], Program]

# A decimal integer standing on its own: not part of an identifier, and not the fraction or
# the exponent of a floating-point literal.
_LITERAL = re.compile(r"(?<![A-Za-z0-9_.])(\d+)[uU]?(?![A-Za-z0-9_.])")

# `INT64_C(3)` pastes its argument onto a suffix, so no expression can take its place; a
# literal in that position has to be the same at every probe or the model is rejected.
_MACRO_ARGUMENT = re.compile(r"[A-Za-z0-9_]\($")

# Lifted literals are evaluated in C's `int`, which the artifact's contract already bounds:
# a count past this would be a buffer no static allocation could hold anyway.
_INT_MAX = 2**31 - 1

# Below this maximum, a dimension has fewer than three sizes above 1 to read the emitted
# code at, which is too few to check an affine reading against a size it was not derived
# from; the general code path includes size 1 as well.
_SMALLEST_GENERAL_MAXIMUM = 4


def specialize(
    build: Builder,
    dims: Sequence[RuntimeDim],
    *,
    dim_bindings: Mapping[str, int],
) -> Program:
    """Emit one C99 artifact after checking the complete bounded shape family."""
    probes = _probe_bindings(dims)
    programs = [_build_at(build, dim_bindings, probe, dims) for probe in probes]
    base = programs[0]
    _check_signatures(programs, dims)
    nodes = tuple(
        replace(
            entry,
            inputs=_shaped(
                entry.inputs,
                [p.nodes[i].inputs for p in programs],
                probes,
                dims,
                entry.id,
            ),
            outputs=_shaped(
                entry.outputs,
                [p.nodes[i].outputs for p in programs],
                probes,
                dims,
                entry.id,
            ),
        )
        for i, entry in enumerate(base.nodes)
    )
    plan = replace(
        base,
        inputs=_shaped(base.inputs, [p.inputs for p in programs], probes, dims, ""),
        outputs=_shaped(base.outputs, [p.outputs for p in programs], probes, dims, ""),
        nodes=nodes,
        runtime_dims=tuple(dims),
        dim_bindings={
            name: value
            for name, value in base.dim_bindings.items()
            if name not in {dim.name for dim in dims}
        },
    )
    seeds = dict(
        zip((tuple(probe.values()) for probe in probes), programs, strict=True)
    )
    del programs

    same_schedule = True
    inplace = set(plan.inplace_pairs)

    def checked(binding: dict[str, int]) -> Program:
        nonlocal same_schedule
        program = seeds.pop(tuple(binding.values()), None)
        if program is None:
            program = _build_at(build, dim_bindings, binding, dims)
        try:
            _check_binding(plan, program, binding, dims)
            same_schedule &= (
                program.buffer_uses == plan.buffer_uses and program.pins == plan.pins
            )
            inplace.intersection_update(program.inplace_pairs)
        except CompileError as error:
            raise CompileError(f"At {_probe_label(binding, dims)}: {error}") from error
        return program

    verified = _specialize_bodies(plan, dims, checked)
    # A single static allocation must be safe in every runtime branch.
    if not same_schedule:
        return replace(verified, buffer_uses=(), inplace_pairs=(), pins=())
    return replace(
        verified,
        inplace_pairs=tuple(pair for pair in plan.inplace_pairs if pair in inplace),
    )


# --------------------------------------------------------------------------------------
# The values the model is compiled at
# --------------------------------------------------------------------------------------


def _build_at(
    build: Builder,
    dim_bindings: Mapping[str, int],
    probe: Mapping[str, int],
    dims: Sequence[RuntimeDim],
) -> Program:
    """Compile at one probe, reporting a failure as one of the whole family.

    A model that only compiles at some sizes — a reshape into a fixed extent the smallest
    size cannot fill, say — is one this artifact cannot be, and the size it broke at is the
    most useful thing to say about it.
    """
    try:
        return build({**dim_bindings, **probe})
    except CompileError as error:
        raise _untrackable(
            f"compiling it at {_probe_label(probe, dims)} failed: {error}", "", dims
        ) from error


def probe_values(dim: RuntimeDim) -> tuple[int, ...]:
    """The sizes one dimension is probed at.

    1, 2 and 3 pin down the small end of the range — where a shape that clamps, saturates
    or rounds parts company with a linear one — and the two largest values anchor the other
    end, so that a fit through the small values has to hold at the capacity as well.
    """
    candidates = {1, 2, 3, dim.maximum - 1, dim.maximum}
    return tuple(sorted(value for value in candidates if 1 <= value <= dim.maximum))


def _probe_bindings(dims: Sequence[RuntimeDim]) -> tuple[dict[str, int], ...]:
    """One probe per (dimension, size), every other dimension held at its maximum.

    The first probe holds every dimension at its maximum: it is the one the artifact's
    buffers, macros and reported footprint are taken from. A last probe moves every
    dimension away from its maximum at once, because the ones above move one at a time — a
    size that is the *product* of two dimensions agrees with a linear reading along each of
    them separately, and parts company with it only where both move together.
    """
    maxima = {dim.name: dim.maximum for dim in dims}
    probes = [dict(maxima)]
    probes += [
        {**maxima, dim.name: value}
        for dim in dims
        for value in probe_values(dim)
        if value != dim.maximum
    ]
    if len(dims) > 1:
        probes.append({dim.name: min(2, dim.maximum) for dim in dims})
    seen: set[tuple[tuple[str, int], ...]] = set()
    distinct = []
    for probe in probes:
        key = tuple(sorted(probe.items()))
        if key not in seen:
            seen.add(key)
            distinct.append(probe)
    return tuple(distinct)


def _bindings(
    dims: Sequence[RuntimeDim],
) -> Iterator[dict[str, int]]:
    """Stream a Cartesian product without materializing the dimension ranges."""
    values = {dim.name: dim.maximum for dim in dims}
    while True:
        yield values.copy()
        for dim in reversed(dims):
            lower = 2 if dim.maximum >= _SMALLEST_GENERAL_MAXIMUM else 1
            if values[dim.name] > lower:
                values[dim.name] -= 1
                break
            values[dim.name] = dim.maximum
        else:
            return


@dataclass(frozen=True)
class _Statement:
    parts: tuple[str | _Fit, ...]

    def render(
        self,
        dims: Sequence[RuntimeDim],
        binding: Mapping[str, int] | None = None,
    ) -> str:
        # Substituting concrete values must recover the exact static call.
        return "".join(
            part if isinstance(part, str) else part.render(dims, binding)
            for part in self.parts
        )


_Body = tuple[_Statement, ...]


def _family_bodies(
    dims: Sequence[RuntimeDim],
    checked: Callable[[dict[str, int]], Program],
    general: Sequence[_Body] = (),
) -> tuple[Program, list[_Body]]:
    probes = [
        probe
        for probe in _probe_bindings(dims)
        if all(
            probe[dim.name] > 1
            for dim in dims
            if dim.maximum >= _SMALLEST_GENERAL_MAXIMUM
        )
    ]
    programs = [checked(probe) for probe in probes]
    base = programs[0]
    bodies = [
        _lift_body(programs, probes, dims, ""),
        *(
            _lift_body([p.nodes[i] for p in programs], probes, dims, node.id)
            for i, node in enumerate(base.nodes)
        ),
    ]
    seeds = dict(zip((tuple(p.values()) for p in probes), programs, strict=True))
    del programs
    reuse = set(range(len(general)))
    for binding in _bindings(dims):
        program = seeds.pop(tuple(binding.values()), None)
        if program is None:
            program = checked(binding)
        entries: tuple[Program | NodeEntry, ...] = (program, *program.nodes)
        if program.functions != base.functions:
            raise _untrackable(
                f"the set of kernels changes at {_probe_label(binding, dims)}", "", dims
            )
        for i, entry in enumerate(entries):
            if tuple(s.render(dims, binding) for s in bodies[i]) != entry.body:
                raise _untrackable(
                    f"the generated calls differ at {_probe_label(binding, dims)}",
                    entry.id if isinstance(entry, NodeEntry) else "",
                    dims,
                )
            if (
                i in reuse
                and tuple(s.render(dims, binding) for s in general[i]) != entry.body
            ):
                reuse.remove(i)
    for i in reuse:
        bodies[i] = general[i]
    return base, bodies


def _specialize_bodies(
    plan: Program,
    dims: Sequence[RuntimeDim],
    checked: Callable[[dict[str, int]], Program],
) -> Program:
    base, bodies = _family_bodies(dims, checked)
    functions = {f.name: f for f in base.functions}
    split = [dim for dim in dims if dim.maximum >= _SMALLEST_GENERAL_MAXIMUM]
    branches: list[list[str]] = [[] for _ in bodies]
    for flags in product((False, True), repeat=len(split)):
        if not any(flags):
            continue
        single = {dim.name for dim, flag in zip(split, flags) if flag}
        family = tuple(
            replace(dim, maximum=1) if dim.name in single else dim for dim in dims
        )
        variant, alternatives = _family_bodies(family, checked, bodies)
        for function in variant.functions:
            previous = functions.setdefault(function.name, function)
            _same(previous, function, f"kernel `{function.name}`", dims)
        condition = " && ".join(
            f"{dim.c_name} {'==' if flag else '>'} 1" for dim, flag in zip(split, flags)
        )
        for index, alternative in enumerate(alternatives):
            if alternative != bodies[index]:
                code = indent(
                    "\n".join(stmt.render(family) for stmt in alternative), "    "
                )
                branches[index].append(
                    f"if ({condition}) {{\n{code}\n    return {plan.prefix.upper()}_OK;\n}}"
                )
    merged = [
        (*guards, *(s.render(dims) for s in body))
        for guards, body in zip(branches, bodies, strict=True)
    ]
    return replace(
        plan,
        functions=tuple(functions.values()),
        body=merged[0],
        nodes=tuple(
            replace(node, body=body) for node, body in zip(plan.nodes, merged[1:])
        ),
    )


# --------------------------------------------------------------------------------------
# Shape families
# --------------------------------------------------------------------------------------


def _shaped(
    tensors: Sequence[IOTensor],
    across: Sequence[Sequence[IOTensor]],
    probes: Sequence[Mapping[str, int]],
    dims: Sequence[RuntimeDim],
    owner: str,
) -> tuple[IOTensor, ...]:
    return tuple(
        replace(
            tensor,
            runtime_shape=_shape_terms(
                [variant[index].shape for variant in across],
                probes,
                dims,
                subject=f"tensor `{tensor.name}`",
                owner=tensor.owner or owner,
            ),
        )
        for index, tensor in enumerate(tensors)
    )


def _shape_terms(
    shapes: Sequence[tuple[int, ...]],
    probes: Sequence[Mapping[str, int]],
    dims: Sequence[RuntimeDim],
    *,
    subject: str,
    owner: str,
) -> tuple[ShapeTerm, ...]:
    """Read one tensor's shape family off the shapes it took at each probe."""
    base = shapes[0]
    if any(len(shape) != len(base) for shape in shapes):
        raise _untrackable(
            f"the rank of {subject} changes with the dimension's value", owner, dims
        )
    return tuple(
        _axis_term(
            [shape[axis] for shape in shapes],
            probes,
            dims,
            subject=subject,
            subject_owner=owner,
            axis=axis,
        )
        for axis in range(len(base))
    )


def _axis_term(
    sizes: Sequence[int],
    probes: Sequence[Mapping[str, int]],
    dims: Sequence[RuntimeDim],
    *,
    subject: str,
    subject_owner: str,
    axis: int,
) -> ShapeTerm:
    """One axis as a constant or as a fixed multiple of one runtime dimension."""
    if len(set(sizes)) == 1:
        return ShapeTerm(sizes[0])
    for dim in dims:
        coefficient, remainder = divmod(sizes[0], dim.maximum)
        if remainder or coefficient < 1:
            continue
        if all(
            size == coefficient * probe[dim.name] for size, probe in zip(sizes, probes)
        ):
            return ShapeTerm(sizes[0], dim.name, coefficient)
    raise _untrackable(
        f"axis {axis} of {subject} is neither a constant nor a constant multiple of a "
        f"runtime dimension ({_observations(probes, sizes, dims)})",
        subject_owner,
        dims,
    )


# --------------------------------------------------------------------------------------
# Lifting the emitted code
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Fit:
    """A literal read as `intercept + sum(slope * dimension value)`."""

    intercept: int
    slopes: tuple[int, ...]
    suffix: str = ""

    def at(self, probe: Mapping[str, int], dims: Sequence[RuntimeDim]) -> int:
        return self.intercept + sum(
            slope * probe[dim.name] for slope, dim in zip(self.slopes, dims)
        )

    def bounds(self, dims: Sequence[RuntimeDim]) -> tuple[int, int]:
        """The smallest and largest values the fit takes anywhere in the dimensions' ranges."""
        low = high = self.intercept
        for slope, dim in zip(self.slopes, dims):
            ends = (slope, slope * dim.maximum)
            low += min(ends)
            high += max(ends)
        return low, high

    def render(
        self, dims: Sequence[RuntimeDim], binding: Mapping[str, int] | None
    ) -> str:
        if binding is not None:
            return f"{self.at(binding, dims)}{self.suffix}"
        # Start at the minimum. Every partial sum then stays inside the
        # verified int32 range even if slope * maximum alone would overflow.
        low, _ = self.bounds(dims)
        terms = [str(low)] if low else []
        for slope, dim in zip(self.slopes, dims):
            if slope > 0:
                terms.append(f"{slope} * ({dim.c_name} - 1)")
            elif slope < 0:
                terms.append(f"{-slope} * ({dim.maximum} - {dim.c_name})")
        expression = "(" + " + ".join(terms or ["0"]) + ")"
        return f"((uint32_t){expression})" if self.suffix else expression


def _lift_body(
    programs: Sequence[Program | NodeEntry],
    probes: Sequence[Mapping[str, int]],
    dims: Sequence[RuntimeDim],
    entry: str,
) -> _Body:
    """One entrypoint's statements, with every size-dependent literal made an expression."""
    bodies = [program.body for program in programs]
    owners = programs[0].body_owners
    where = f"node entrypoint `{entry}`" if entry else "the model entrypoint"
    if len({len(body) for body in bodies}) != 1:
        raise _untrackable(
            f"the code emitted for {where} changes shape with the dimension's value",
            "",
            dims,
        )
    return tuple(
        _lift_statement(
            [body[index] for body in bodies],
            probes,
            dims,
            owner=owners[index] if index < len(owners) else "",
        )
        for index in range(len(bodies[0]))
    )


def _lift_statement(
    variants: Sequence[str],
    probes: Sequence[Mapping[str, int]],
    dims: Sequence[RuntimeDim],
    *,
    owner: str,
) -> _Statement:
    separators, tokens = zip(*(_split(variant) for variant in variants))
    if len(set(separators)) != 1:
        raise _untrackable(
            "the code emitted for it is not the same at every size", owner, dims
        )
    pieces = list(separators[0])
    lifted = [
        _lift_literal(
            [token[index] for token in tokens],
            probes,
            dims,
            owner=owner,
            # A literal an expression cannot stand in for: a macro pastes its argument onto
            # a suffix, and one inside a string literal is text rather than a size.
            pasted=bool(_MACRO_ARGUMENT.search(pieces[index]))
            or '"' in "".join(pieces[: index + 1]),
        )
        for index in range(len(tokens[0]))
    ]
    parts: list[str | _Fit] = [pieces[0]]
    for literal, piece in zip(lifted, pieces[1:], strict=True):
        parts.extend((literal, piece))
    return _Statement(tuple(parts))


def _split(text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """`text` as the runs between its integer literals, and the literals themselves."""
    separators, literals, position = [], [], 0
    for match in _LITERAL.finditer(text):
        separators.append(text[position : match.start()])
        literals.append(match.group(0))
        position = match.end()
    separators.append(text[position:])
    return tuple(separators), tuple(literals)


def _lift_literal(
    literals: Sequence[str],
    probes: Sequence[Mapping[str, int]],
    dims: Sequence[RuntimeDim],
    *,
    owner: str,
    pasted: bool,
) -> str | _Fit:
    if len(set(literals)) == 1:
        return literals[0]
    if pasted:
        raise _untrackable(
            "a value it pastes into a macro or a string depends on the dimension's value",
            owner,
            dims,
        )
    values = [int(literal.rstrip("uU")) for literal in literals]
    fit = _fit(values, probes, dims)
    if fit is None:
        raise _untrackable(
            "a size in the code emitted for it does not scale linearly with the "
            f"dimension's value ({_observations(probes, values, dims)})",
            owner,
            dims,
        )
    low, high = fit.bounds(dims)
    if low < 0 or high > _INT_MAX:
        raise _untrackable(
            f"a size in the code emitted for it runs to {low}..{high} across the "
            "dimension's range, which no buffer of the artifact could be indexed by",
            owner,
            dims,
        )
    return replace(fit, suffix=literals[0].lstrip("0123456789"))


def _fit(
    values: Sequence[int],
    probes: Sequence[Mapping[str, int]],
    dims: Sequence[RuntimeDim],
) -> _Fit | None:
    """The one affine reading of `values`, or None where they do not admit one.

    Every probe holds all but one dimension at its maximum, so each slope follows from the
    pair of probes that differ in that dimension alone; the reading is then checked against
    every probe, which is what rejects a size that is quadratic in a dimension, that
    saturates, or that mixes two dimensions into a product.
    """
    slopes = []
    for dim in dims:
        pair = next(
            (
                index
                for index, probe in enumerate(probes)
                if probe[dim.name] != dim.maximum
                and all(
                    probe[other.name] == other.maximum
                    for other in dims
                    if other is not dim
                )
            ),
            None,
        )
        if pair is None:
            slopes.append(0)
            continue
        rise = values[0] - values[pair]
        run = dim.maximum - probes[pair][dim.name]
        if rise % run:
            return None
        slopes.append(rise // run)
    fit = _Fit(
        intercept=values[0] - sum(s * d.maximum for s, d in zip(slopes, dims)),
        slopes=tuple(slopes),
    )
    if any(fit.at(probe, dims) != value for probe, value in zip(probes, values)):
        return None
    return fit


# --------------------------------------------------------------------------------------
# What every probe has to agree on
# --------------------------------------------------------------------------------------


def _check_signatures(programs: Sequence[Program], dims: Sequence[RuntimeDim]) -> None:
    """Which entrypoints the artifact publishes, and what each takes, is size-independent.

    Read at *every* probe, the degenerate ones included: the shapes checked against these
    signatures are the model's own semantics, not a form some kernel happened to emit.
    """
    base = programs[0]
    shapes = [
        (len(program.inputs), len(program.outputs), program.requires_rng)
        + tuple(
            (
                entry.id,
                entry.symbol,
                len(entry.inputs),
                len(entry.outputs),
                entry.requires_rng,
            )
            for entry in program.nodes
        )
        for program in programs
    ]
    if len(set(shapes)) != 1:
        raise _untrackable(
            f"the entrypoints of `{base.prefix}` change with the dimension's value",
            "",
            dims,
        )


def _check_binding(
    plan: Program,
    actual: Program,
    binding: Mapping[str, int],
    dims: Sequence[RuntimeDim],
) -> None:
    _check_signatures((plan, actual), dims)
    template: tuple[Program | NodeEntry, ...] = (plan, *plan.nodes)
    concrete_entries: tuple[Program | NodeEntry, ...] = (actual, *actual.nodes)
    for expected, observed in zip(template, concrete_entries, strict=True):
        for tensor, concrete in zip(
            (*expected.inputs, *expected.outputs), (*observed.inputs, *observed.outputs)
        ):
            shape = tuple(term.extent(binding) for term in tensor.runtime_shape)
            if (
                tensor.name != concrete.name
                or tensor.c_name != concrete.c_name
                or tensor.elem_type != concrete.elem_type
                or tensor.length_name != concrete.length_name
                or tensor.length_axis != concrete.length_axis
                or tensor.nullable != concrete.nullable
                or tensor.map_key != concrete.map_key
                or concrete.shape != shape
            ):
                raise _untrackable(
                    f"the signature of tensor `{tensor.name}` differs from its static build",
                    tensor.owner,
                    dims,
                )

    for one, another in zip(plan.weights, actual.weights):
        _same(one, another, f"the constant `{one.name}` it embeds", dims)
    _same(plan.weights, actual.weights, "the constant data it embeds", dims)
    _same(
        plan.labels, actual.labels, "the set of class-label tables it publishes", dims
    )
    _check_capacity(plan.scratch, actual.scratch, dims)


def _same(
    base: object, other: object, subject: str, dims: Sequence[RuntimeDim]
) -> None:
    if base != other:
        raise _untrackable(f"{subject} changes with the dimension's value", "", dims)


def _check_capacity(
    base: Sequence[StaticBuffer],
    other: Sequence[StaticBuffer],
    dims: Sequence[RuntimeDim],
) -> None:
    """The buffers planned at the maxima have to hold every smaller size as well."""
    sized = {buffer.symbol: buffer for buffer in base}
    for buffer in other:
        capacity = sized.get(buffer.symbol)
        if (
            capacity is None
            or capacity.elem_type != buffer.elem_type
            or capacity.call_local != buffer.call_local
        ):
            raise _untrackable(
                f"the buffer `{buffer.symbol}` it reserves depends on the dimension's "
                "value",
                "",
                dims,
            )
        if capacity.declared_count < buffer.declared_count:
            raise _untrackable(
                f"the buffer `{buffer.symbol}` needs {buffer.declared_count} elements at "
                f"a smaller size than the {capacity.declared_count} it is given at the maximum",
                "",
                dims,
            )


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------


def _untrackable(detail: str, owner: str, dims: Sequence[RuntimeDim]) -> CompileError:
    named = ", ".join(f"`{dim.name}`" for dim in dims)
    where = f"Node `{owner}`: " if owner else ""
    # With such a maximum, size 1 is one of the sizes the emitted code is read at (see
    # the singleton split), and a kernel emits a different — still correct — form there,
    # which is a failure of the schedule rather than of the model.
    hint = (
        f" A maximum below {_SMALLEST_GENERAL_MAXIMUM} leaves too few sizes above 1 to "
        "read the code at; try a larger one."
        if any(dim.maximum < _SMALLEST_GENERAL_MAXIMUM for dim in dims)
        else ""
    )
    return CompileError(
        f"{where}{detail}. Runtime dimension(s) {named} cannot be tracked through this "
        f"model; pin them via `dim_bindings` to compile it.{hint}"
    )


def _probe_label(probe: Mapping[str, int], dims: Sequence[RuntimeDim]) -> str:
    return ", ".join(f"{dim.name}={probe[dim.name]}" for dim in dims)


def _observations(
    probes: Sequence[Mapping[str, int]],
    values: Sequence[int],
    dims: Sequence[RuntimeDim],
) -> str:
    return ", ".join(
        f"{_probe_label(probe, dims)} -> {value}"
        for probe, value in zip(probes, values)
    )
