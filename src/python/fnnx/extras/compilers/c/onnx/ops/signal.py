"""Discrete and short-time Fourier transforms.

Full complex transforms use radix-2 decimation in frequency and evaluate the remaining
odd-size transforms in symmetric pairs. Only a single odd block needs scratch.
The real and one-sided transforms evaluate each bin directly in double precision.

What varies between calls is addressing, not code: the transformed axis is read as an outer
block count, an inner stride and an extent, so one kernel per element type serves every axis,
rank and length. Runtime axes, lengths and steps are accepted only when they produce the
complete output shape that the model declares.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from string import Template
from textwrap import indent

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import c_type
from fnnx.extras.compilers.c.onnx.emit import INVALID_ARGUMENT_STATUS
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    ScratchBuffer,
    TensorRef,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.axes import call_kernel, kernel_name, verify_shape

# DFT-20 moved the axis from an attribute to an operand; the two revisions are otherwise the
# same transform. STFT has had a single revision since opset 17.
_AXIS_AS_OPERAND = 20
_DFT_VERSIONS = (17, _AXIS_AS_OPERAND)
_STFT_VERSIONS = (17,)

# Where that operand sits, and what the node transforms when it is left out: the last signal
# axis, the one before the real/imaginary pair. Revision 17's attribute defaults to the first
# signal axis instead, which its schema states and `int_attribute` reads.
_AXIS_INPUT = 2
_DEFAULT_AXIS = -2

# The last axis of a signal tensor holds a real value alone or a real and an imaginary part.
_SIGNAL_COMPONENTS = (1, 2)

# 2*pi to more digits than a double carries, so the constant is the nearest representable
# one however the C compiler parses it.
_TURN = "6.283185307179586476925286766559"

_ROOT_TEMPLATE = Template("""\
static void $name(size_t phase, size_t length, double* c, double* s)
{
    const size_t folded = phase > length / 2 ? length - phase : phase;
    /* The axis-aligned roots are exact even at large input amplitudes. */
    if (!folded || (length % 2 == 0 && folded == length / 2)) {
        *c = folded ? -1.0 : 1.0;
        *s = 0.0;
    } else if (length % 4 == 0 && folded == length / 4) {
        *c = 0.0;
        *s = 1.0;
    } else {
        const double angle = $turn * (double)folded / (double)length;
        *c = cos(angle);
        *s = sin(angle);
    }
    if (phase > length / 2) *s = -*s;
}""")


_ADVANCE_TEMPLATE = Template("""\
static size_t $name(size_t phase, size_t step, size_t length)
{
    /* Neither term * bin nor phase + step need fit in size_t. */
    return phase >= length - step ? phase - (length - step) : phase + step;
}""")


_REVERSE_TEMPLATE = Template("""\
static size_t $name(size_t index, size_t blocks)
{
    size_t offset = 0;
    while (blocks > 1) {
        offset = offset * 2 + index % 2;
        index /= 2;
        blocks /= 2;
    }
    return offset;
}""")


_COMPLEX_TEMPLATE = Template("""\
static void $name(
    $element* out,
    const $element* in,
    size_t outer,
    size_t inner,
    size_t samples,
    size_t length,
    int inverse,
    $element* work)
{
    const $element scale = inverse ? ($element)1 / ($element)length : ($element)1;
    size_t lead, trail, odd = length;
    while (odd % 2 == 0) odd /= 2;
    const size_t blocks = length / odd;
    for (lead = 0; lead < outer; ++lead) {
        for (trail = 0; trail < inner; ++trail) {
            const size_t from = (lead * samples * inner + trail) * 2;
            const size_t to = (lead * length * inner + trail) * 2;
            size_t start, j, group;
            /* Pre-permute the output for radix-2 decimation in frequency.
               Each odd block occupies bins start, start + blocks, ... */
            for (start = 0; start < blocks; ++start) {
                size_t sample = $reverse(start, blocks) * odd;
                for (j = 0; j < odd; ++j, ++sample) {
                    const size_t at = to + 2 * (start + j * blocks) * inner;
                    out[at] = sample < samples ? in[from + 2 * sample * inner] : 0;
                    out[at + 1] = sample < samples ? in[from + 2 * sample * inner + 1] : 0;
                }
            }
            for (group = 1; group < blocks; group *= 2) {
                const size_t span = length / group;
                for (start = 0; start < blocks; start += 2 * group) {
                    const size_t base = $reverse(start, blocks) * odd;
                    for (j = 0; j < odd; ++j) {
                        const size_t phase = base + j;
                        double cosine, sine;
                        $root(phase, span, &cosine, &sine);
                        const $element c = ($element)cosine;
                        const $element s = ($element)(inverse ? sine : -sine);
                        size_t k;
                        for (k = 0; k < group; ++k) {
                            $element* a = out + to + 2 * (start + k + j * blocks) * inner;
                            $element* b = a + 2 * group * inner;
                            const $element re = a[0] - b[0];
                            const $element im = a[1] - b[1];
                            a[0] += b[0];
                            a[1] += b[1];
                            b[0] = re * c - im * s;
                            b[1] = re * s + im * c;
                        }
                    }
                }
            }
            if (odd == 1) {
                if (inverse) {
                    for (j = 0; j < length; ++j) {
                        out[to + 2 * j * inner] *= scale;
                        out[to + 2 * j * inner + 1] *= scale;
                    }
                }
                continue;
            }
            /* Only one odd-size block needs scratch while it is overwritten. */
            for (start = 0; start < blocks; ++start) {
                for (j = 0; j < odd; ++j) {
                    const size_t at = to + 2 * (start + j * blocks) * inner;
                    work[2 * j] = out[at];
                    work[2 * j + 1] = out[at + 1];
                }
                for (j = 0; j < odd; ++j) {
                    const size_t at = to + 2 * (start + j * blocks) * inner;
                    $element cr = work[0], ci = work[1], sr = 0, si = 0;
                    size_t k, phase = 0;
                    /* Opposite positions share a cosine and have opposite sines. */
                    for (k = 1; k <= odd / 2; ++k) {
                        const $element* a = work + 2 * k;
                        const $element* b = work + 2 * (odd - k);
                        phase = $advance(phase, j, odd);
                        double cosine, sine;
                        $root(phase, odd, &cosine, &sine);
                        const $element c = ($element)cosine;
                        const $element s = ($element)(inverse ? sine : -sine);
                        cr += (a[0] + b[0]) * c;
                        ci += (a[1] + b[1]) * c;
                        sr += (a[0] - b[0]) * s;
                        si += (a[1] - b[1]) * s;
                    }
                    out[at] = (cr - si) * scale;
                    out[at + 1] = (ci + sr) * scale;
                }
            }
        }
    }
}""")


_DFT_TEMPLATE = Template("""\
static void $name(
    $element* out,
    const $element* in,
    size_t outer,
    size_t inner,
    size_t samples,
    size_t bins,
    size_t length,
    size_t components,
    size_t written,
    int inverse,
    int mirrored)
{
    const size_t terms = mirrored ? length : (samples < length ? samples : length);
    size_t lead, trail, bin, term;
    for (lead = 0; lead < outer; ++lead) {
        for (trail = 0; trail < inner; ++trail) {
            const size_t from = (lead * samples * inner + trail) * components;
            const size_t to = (lead * bins * inner + trail) * written;
            for (bin = 0; bin < bins; ++bin) {
                double real = 0.0;
                double imaginary = 0.0;
                size_t phase = 0;
                for (term = 0; term < terms; ++term) {
                    const int conjugated = mirrored && term > length / 2;
                    const size_t source = conjugated ? length - term : term;
                    if (source < samples) {
                        const size_t at = from + source * inner * components;
                        double cosine, sine;
                        $root(phase, length, &cosine, &sine);
                        if (!inverse) sine = -sine;
                        const double re = (double)in[at];
                        double im = components == 2 ? (double)in[at + 1] : 0.0;
                        if (conjugated) {
                            im = -im;
                        }
                        real += re * cosine - im * sine;
                        imaginary += re * sine + im * cosine;
                    }
                    phase = $advance(phase, bin, length);
                }
                if (inverse) {
                    real /= (double)length;
                    imaginary /= (double)length;
                }
                out[to + bin * inner * written] = ($element)real;
                if (written == 2) {
                    out[to + bin * inner * written + 1] = ($element)imaginary;
                }
            }
        }
    }
}""")

_STFT_TEMPLATE = Template("""\
static void $name(
    $element* out,
    const $element* in,
    const $element* window,
    size_t batch,
    size_t signal,
    size_t components,
    size_t frames,
    size_t step,
    size_t length,
    size_t bins)
{
    size_t index, frame, bin, term;
    for (index = 0; index < batch; ++index) {
        for (frame = 0; frame < frames; ++frame) {
            for (bin = 0; bin < bins; ++bin) {
                double real = 0.0;
                double imaginary = 0.0;
                size_t phase = 0;
                for (term = 0; term < length; ++term) {
                    const size_t sample = frame * step + term;
                    if (sample < signal) {
                        const size_t at = (index * signal + sample) * components;
                        const double weight =
                            window != NULL ? (double)window[term] : 1.0;
                        double cosine, sine;
                        $root(phase, length, &cosine, &sine);
                        sine = -sine;
                        const double re = weight * (double)in[at];
                        const double im =
                            components == 2 ? weight * (double)in[at + 1] : 0.0;
                        real += re * cosine - im * sine;
                        imaginary += re * sine + im * cosine;
                    }
                    phase = $advance(phase, bin, length);
                }
                out[((index * frames + frame) * bins + bin) * 2] = ($element)real;
                out[((index * frames + frame) * bins + bin) * 2 + 1] =
                    ($element)imaginary;
            }
        }
    }
}""")

_NORMALIZE_TEMPLATE = Template("""\
static int64_t $name(int64_t axis, int64_t rank)
{
    return (axis < 0) ? (axis + rank) : axis;
}""")


@dataclass(frozen=True)
class _Transform:
    """One DFT call site: the shape it writes, and the addressing it walks to write it.

    `leading` and `trailing` are the operand's extents before and after the transformed axis,
    the trailing ones less the real/imaginary axis: a block of transforms per coordinate of
    the first, one stride apart for each coordinate of the second. `mirrored` marks the
    inverse one-sided transform, whose operand holds only the non-redundant half of a
    spectrum the conjugate symmetry fills back in — which is also the one transform writing
    a real result rather than a complex one.
    """

    leading: tuple[int, ...]
    trailing: tuple[int, ...]
    samples: int
    bins: int
    length: int
    components: int
    mirrored: bool
    inverse: bool

    @property
    def written(self) -> int:
        return 1 if self.mirrored else 2

    @property
    def shape(self) -> tuple[int, ...]:
        return (*self.leading, self.bins, *self.trailing, self.written)

    def arguments(
        self, result: TensorRef, source: TensorRef, workspace: str | None
    ) -> list[str]:
        common = [
            result.expr,
            source.expr,
            f"{math.prod(self.leading)}u",
            f"{math.prod(self.trailing)}u",
            f"{self.samples}u",
        ]
        if workspace is not None:
            return [*common, f"{self.length}u", str(int(self.inverse)), workspace]
        return [
            *common,
            f"{self.bins}u",
            f"{self.length}u",
            f"{self.components}u",
            f"{self.written}u",
            str(int(self.inverse)),
            str(int(self.mirrored)),
        ]


def _phase_functions(prefix: str) -> tuple[CFunction, CFunction]:
    root = f"{prefix}_signal_root"
    advance = f"{prefix}_signal_advance"
    return (
        CFunction(root, _ROOT_TEMPLATE.substitute(name=root, turn=_TURN)),
        CFunction(advance, _ADVANCE_TEMPLATE.substitute(name=advance)),
    )


def _complex_workspace(length: int, variable: bool) -> int:
    # Odd factors are not monotone across a bounded dimension family.
    if variable:
        return 2 * length
    while length % 2 == 0:
        length //= 2
    return 0 if length == 1 else 2 * length


def _dft(context: NodeContext) -> NodeEmission:
    source = context.require_input(0)
    result = context.require_output(0)
    rank = _signal_rank(context, source)
    inverse = context.int_attribute("inverse") != 0
    onesided = context.int_attribute("onesided") != 0
    if len(result.shape) != rank:
        raise CompileError(f"Node `{context.label}`: DFT must preserve the input rank.")
    operand = context.optional_input(1)
    length = _integer_operand(context, 1) if operand is not None else None
    runtime_length = operand if length is None else None
    fixed = _fixed_axis(context, rank)
    element = c_type(result.elem_type)
    full_complex = source.shape[-1] == 2 and not onesided
    name = kernel_name(context, "complex" if full_complex else "direct", element)
    template = _COMPLEX_TEMPLATE if full_complex else _DFT_TEMPLATE
    reverse = kernel_name(context, "reverse")
    root, advance = _phase_functions(context.prefix)
    kernel = CFunction(
        name,
        template.substitute(
            name=name,
            element=element,
            root=root.name,
            advance=advance.name,
            reverse=reverse,
        ),
    )
    functions: tuple[CFunction, ...] = (root, advance, kernel)
    if full_complex:
        functions = (
            root,
            advance,
            CFunction(reverse, _REVERSE_TEMPLATE.substitute(name=reverse)),
            kernel,
        )
    workspace = kernel_name(context, "work", element) if full_complex else None
    max_work = 0
    calls = {}
    for axis in (fixed,) if fixed is not None else range(rank - 1):
        choices = {}
        for candidate in _lengths(
            length, runtime_length, result.shape[axis], onesided and not inverse
        ):
            plan = _plan(
                source.shape, axis, inverse=inverse, onesided=onesided, length=candidate
            )
            if fixed is not None and runtime_length is None:
                verify_shape(context, result, plan.shape)
                if result.elem_count == 0:
                    return NodeEmission(functions=(), statements=())
                _verify_length(context, plan.length)
            if plan.shape == result.shape and plan.length > 0:
                buffer = workspace
                if workspace:
                    required = _complex_workspace(
                        plan.length, context.runtime_shapes and length is None
                    )
                    max_work = max(max_work, required)
                    if not required:
                        buffer = "NULL"
                choices[plan.length] = call_kernel(
                    name, plan.arguments(result, source, buffer)
                )
        if choices:
            calls[axis] = _select_length(context, runtime_length, choices)
    if not calls:
        raise CompileError(
            f"Node `{context.label}`: no DFT axis and length produce the declared shape {list(result.shape)}."
        )
    scratch = (
        (ScratchBuffer(workspace, result.elem_type, max_work, call_local=True),)
        if workspace is not None and max_work
        else ()
    )
    if fixed is not None:
        return NodeEmission(
            functions=functions, statements=(calls[fixed],), scratch=scratch
        )
    normalize = _normalize_helper(context.prefix)
    axis_operand = context.require_input(_AXIS_INPUT)
    return NodeEmission(
        functions=(normalize, *functions),
        statements=(_dispatch(context, axis_operand, rank, calls, normalize),),
        scratch=scratch,
    )


def _stft(context: NodeContext) -> NodeEmission:
    signal = context.require_input(0)
    result = context.require_output(0)
    if len(signal.shape) != 3:
        raise CompileError(
            f"Node `{context.label}`: `STFT` was given `{signal.name}` of shape "
            f"{list(signal.shape)}; ONNX defines its signal as "
            "[batch_size][signal_length][1 or 2]."
        )
    batch, samples, components = signal.shape
    _verify_components(context, signal, components)
    window = context.optional_input(2)
    step = _integer_operand(context, 1)
    if step is not None and step < 1:
        raise CompileError(
            f"Node `{context.label}`: `STFT` steps {step} sample(s) between frames; ONNX "
            "defines the step as the samples to advance by, which is positive."
        )
    length = _frame_length(context, window)
    onesided = context.int_attribute("onesided") != 0
    frames, bins = _frame_layout(context, step, length, onesided)
    if step is not None and length is not None and result.elem_count == 0:
        return NodeEmission(functions=(), statements=())
    element = c_type(result.elem_type)
    name = kernel_name(context, element)
    root, advance = _phase_functions(context.prefix)
    definition = _STFT_TEMPLATE.substitute(
        name=name, element=element, root=root.name, advance=advance.name
    )
    runtime_length = context.optional_input(3) if length is None else None
    choices = {}
    for candidate in _lengths(length, runtime_length, bins, onesided):
        if candidate is None or (window is not None and window.elem_count != candidate):
            continue
        if (candidate // 2 + 1 if onesided else candidate) != bins:
            continue
        selected = _step_for_frames(context, samples - candidate, frames, step)
        if selected is None:
            continue
        guard, step_expr = selected
        arguments = [
            result.expr,
            signal.expr,
            "NULL" if window is None else window.expr,
            f"{batch}u",
            f"{samples}u",
            f"{components}u",
            f"{frames}u",
            step_expr,
            f"{candidate}u",
            f"{bins}u",
        ]
        choices[candidate] = guard + call_kernel(name, arguments)
    if not choices:
        raise CompileError(
            f"Node `{context.label}`: no STFT length and step produce the declared shape {list(result.shape)}."
        )
    return NodeEmission(
        functions=(root, advance, CFunction(name, definition)),
        statements=(_select_length(context, runtime_length, choices),),
    )


def _frame_layout(
    context: NodeContext, step: int | None, length: int | None, onesided: bool
) -> tuple[int, int]:
    batch, samples, _ = context.require_input(0).shape
    result = context.require_output(0)
    if length is not None:
        _verify_length(context, length)
    if step is not None and length is not None:
        bins = length // 2 + 1 if onesided else length
        frames = 1 + (samples - length) // step
        if frames < 0:
            raise CompileError(
                f"Node `{context.label}`: `STFT` frames of {length} sample(s) do not fit a "
                f"signal of {samples}; not one whole frame can be taken."
            )
        verify_shape(context, result, (batch, frames, bins, 2))
    if len(result.shape) != 4 or result.shape[0] != batch or result.shape[3] != 2:
        raise CompileError(
            f"Node `{context.label}`: invalid declared STFT shape {list(result.shape)}."
        )
    return result.shape[1], result.shape[2]


def _step_for_frames(
    context: NodeContext, span: int, frames: int, step: int | None
) -> tuple[str, str] | None:
    """Invert frames = 1 + floor(span / step) for positive integral steps."""
    if frames == 0:
        if span >= 0:
            return None
        low, high = -span, None
    elif span < 0:
        return None
    else:
        low = span // frames + 1
        high = span // (frames - 1) if frames > 1 else None
    if high is not None and low > high:
        return None
    if step is not None:
        if step < low or (high is not None and step > high):
            return None
        return "", f"{step}u"
    expr = f"{context.require_input(1).expr}[0]"
    tests = [f"{expr} < {low}"]
    if high is not None:
        tests.append(f"{expr} > {high}")
    status = f"{context.prefix.upper()}_{INVALID_ARGUMENT_STATUS}"
    guard = f"if ({' || '.join(tests)}) {{\n    return {status};\n}}\n"
    return guard, f"(size_t){expr}"


def _lengths(
    fixed: int | None, operand: TensorRef | None, bins: int, halved: bool
) -> tuple[int | None, ...]:
    """A one-sided spectrum can represent either an even or an odd signal."""
    if operand is None:
        return (fixed,)
    if not halved:
        return (bins,) if bins else ()
    return tuple(n for n in (2 * bins - 2, 2 * bins - 1) if n > 0)


def _select_length(
    context: NodeContext, operand: TensorRef | None, choices: dict[int, str]
) -> str:
    if operand is None:
        return next(iter(choices.values()))
    branches = [
        f"if ({operand.expr}[0] == {n}) {{\n{indent(call, '    ')}\n}}"
        for n, call in choices.items()
    ]
    branches.append(
        f"{{\n    return {context.prefix.upper()}_{INVALID_ARGUMENT_STATUS};\n}}"
    )
    return " else ".join(branches)


def _plan(
    shape: Sequence[int],
    axis: int,
    *,
    inverse: bool,
    onesided: bool,
    length: int | None,
) -> _Transform:
    """How the transform along `axis` addresses the tensor, and the result it writes.

    An absent `dft_length` is the extent of the axis itself, except for the inverse one-sided
    transform, whose operand holds only the non-redundant half of an even-length spectrum.
    """
    samples = shape[axis]
    mirrored = inverse and onesided
    if length is None:
        length = 2 * (samples - 1) if mirrored else samples
    return _Transform(
        leading=tuple(shape[:axis]),
        trailing=tuple(shape[axis + 1 : -1]),
        samples=samples,
        bins=length // 2 + 1 if onesided and not inverse else length,
        length=length,
        components=shape[-1],
        mirrored=mirrored,
        inverse=inverse,
    )


def _signal_rank(context: NodeContext, source: TensorRef) -> int:
    """The operand's rank, once it is one a transform is defined over."""
    rank = len(source.shape)
    if rank < 2:
        raise CompileError(
            f"Node `{context.label}`: `DFT` was given `{source.name}` of shape "
            f"{list(source.shape)}; ONNX defines its input as at least one signal axis "
            "followed by the axis holding the real and imaginary parts."
        )
    _verify_components(context, source, source.shape[-1])
    return rank


def _verify_components(
    context: NodeContext, source: TensorRef, components: int
) -> None:
    if components not in _SIGNAL_COMPONENTS:
        raise CompileError(
            f"Node `{context.label}`: the last axis of `{source.name}` measures "
            f"{components}; ONNX defines it as 1 for a real signal and 2 for a complex one."
        )

    if context.int_attribute("onesided"):
        inverse = context.node.op_type == "DFT" and context.int_attribute("inverse")
        if components != (2 if inverse else 1):
            raise CompileError(
                f"Node `{context.label}`: a one-sided transform requires "
                f"{'complex' if inverse else 'real'} input."
            )


def _verify_length(context: NodeContext, length: int) -> None:
    if length < 1:
        raise CompileError(
            f"Node `{context.label}`: `{context.node.op_type}` was given a transform "
            f"length of {length}; ONNX defines nothing for a transform over no samples "
            "at all."
        )


def _fixed_axis(context: NodeContext, rank: int) -> int | None:
    """The axis this node transforms, or None where it names one only at run time."""
    if context.since_version < _AXIS_AS_OPERAND:
        return _checked_axis(context, context.int_attribute("axis"), rank)
    if context.optional_input(_AXIS_INPUT) is None:
        return _checked_axis(context, _DEFAULT_AXIS, rank)
    axis = _integer_operand(context, _AXIS_INPUT)
    return _checked_axis(context, axis, rank) if axis is not None else None


def _checked_axis(context: NodeContext, axis: int, rank: int) -> int:
    """An ONNX DFT axis, which may count from the end, as an index into the operand.

    The last axis holds the real and imaginary parts rather than a signal, so it is the one
    axis of the operand no transform may be taken along.
    """
    if not -rank <= axis < rank - 1 or axis == -1:
        raise CompileError(
            f"Node `{context.label}`: `DFT` transforms axis {axis} of a rank-{rank} "
            "operand; ONNX defines the axis over [-rank, -2] and [0, rank - 2], the last "
            "axis being the real and imaginary parts rather than a signal."
        )
    return axis + rank if axis < 0 else axis


def _integer_operand(context: NodeContext, index: int) -> int | None:
    operand = context.require_input(index)
    if operand.elem_count != 1 or operand.elem_type not in (
        TensorProto.INT32,
        TensorProto.INT64,
    ):
        raise CompileError(
            f"Node `{context.label}`: `{operand.name}` must hold a single integer."
        )
    fixed = context.constant_input(index)
    return int(fixed.reshape(-1)[0]) if fixed is not None else None


def _frame_length(context: NodeContext, window: TensorRef | None) -> int | None:
    """How many samples one frame holds, from whichever operand the node states it with.

    ONNX takes it from `frame_length`, and from the window's own extent where the node
    passes a window instead; a node passing both states the same number twice.
    """
    stated = context.optional_input(3)
    spanned = _window_span(context, window)
    if stated is None:
        if spanned is None:
            raise CompileError(
                f"Node `{context.label}`: `STFT` states neither a window nor a frame "
                "length; ONNX defines the frame from one of the two."
            )
        return spanned
    length = _integer_operand(context, 3)
    if length is not None and spanned is not None and spanned != length:
        raise CompileError(
            f"Node `{context.label}`: `STFT` was given a window of {spanned} sample(s) and "
            f"a frame length of {length}; ONNX defines a node stating both as stating the "
            "same number twice."
        )
    return length


def _window_span(context: NodeContext, window: TensorRef | None) -> int | None:
    if window is None:
        return None
    if len(window.shape) != 1:
        raise CompileError(
            f"Node `{context.label}`: `STFT` was given the window `{window.name}` of shape "
            f"{list(window.shape)}; ONNX defines it as a single sequence of weights."
        )
    return window.shape[0]


def _normalize_helper(prefix: str) -> CFunction:
    """An axis counted from the end, resolved against a rank, both known only as values."""
    name = f"{prefix}_normalized_axis"
    return CFunction(name, _NORMALIZE_TEMPLATE.substitute(name=name))


def _dispatch(
    context: NodeContext,
    operand: TensorRef,
    rank: int,
    calls: dict[int, str],
    normalize: CFunction,
) -> str:
    """The transform for whichever axis the operand names at run time, or an argument error.

    The axis is resolved through a function rather than into a local, so that the statement
    introduces no identifier of its own — one would shadow the entrypoint parameter a tensor
    of the same name is emitted as.
    """
    cases = []
    for axis, call in sorted(calls.items()):
        cases.append(f"case {axis}:")
        cases.extend(f"    {line}" if line else "" for line in call.splitlines())
        cases.append("    break;")
    return "\n".join(
        [
            f"switch ({normalize.name}((int64_t){operand.expr}[0], {rank})) {{",
            *cases,
            "default:",
            f"    return {context.prefix.upper()}_{INVALID_ARGUMENT_STATUS};",
            "}",
        ]
    )


register_kernel("", "DFT", _DFT_VERSIONS, _dft)
register_kernel("", "STFT", _STFT_VERSIONS, _stft)
