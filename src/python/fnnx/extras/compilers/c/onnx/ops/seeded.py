"""Seed-explicit training Dropout with the ONNX reference's per-call stream."""

from __future__ import annotations

from string import Template

from onnx import AttributeProto, TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import FLOAT_TYPES, c_type
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    ScratchBuffer,
    TensorRef,
)
from fnnx.extras.compilers.c.onnx.ops.axes import checked_call, kernel_name

# MT19937 single-word seeding and NumPy RandomState's 53-bit double draw.
_SEED = Template("""static void $name(uint32_t* state, uint32_t seed)
{
    size_t i;
    state[0] = seed;
    for (i = 1; i < 624; ++i) {
        const uint32_t prev = state[i - 1];
        state[i] = 1812433253u * (prev ^ (prev >> 30)) + (uint32_t)i;
    }
}""")

_NEXT = Template("""static uint32_t $name(uint32_t* state, size_t* cursor)
{
    uint32_t value;
    if (*cursor == 624) {
        size_t i;
        for (i = 0; i < 624; ++i) {
            const uint32_t x = (state[i] & 0x80000000u)
                | (state[(i + 1) % 624] & 0x7fffffffu);
            state[i] = state[(i + 397) % 624] ^ (x >> 1)
                ^ ((x & 1u) ? 0x9908b0dfu : 0u);
        }
        *cursor = 0;
    }
    value = state[(*cursor)++];
    value ^= value >> 11;
    value ^= (value << 7) & 0x9d2c5680u;
    value ^= (value << 15) & 0xefc60000u;
    return value ^ (value >> 18);
}""")

_UNIFORM = Template("""static double $name(uint32_t* state, size_t* cursor)
{
    const uint32_t high = $next(state, cursor) >> 5;
    const uint32_t low = $next(state, cursor) >> 6;
    return (high * 67108864.0 + low) / 9007199254740992.0;
}""")

_DROPOUT = Template("""static int $name(
    $element* out,
    uint8_t* mask,
    const $element* in,
    size_t count,
    $ratio ratio,
    uint8_t training,
    uint32_t seed,
    uint32_t* state)
{
    size_t i;
    size_t cursor = 624;
    $ratio scale;
    if (!training || ratio == 0) {
        for (i = 0; i < count; ++i) {
            out[i] = in[i];
            if (mask != NULL) mask[i] = 1;
        }
        return 0;
    }
    if (!(ratio > 0 && ratio < 1)) return 1;
    scale = 1 / (1 - ratio);
    $init(state, seed);
    for (i = 0; i < count; ++i) {
        const uint8_t keep = $uniform(state, &cursor) >= ratio;
        out[i] = ($element)(in[i] * keep * scale);
        if (mask != NULL) mask[i] = keep;
    }
    return 0;
}""")


def seeded_dropout(
    context: NodeContext,
    mode: TensorRef,
    ratio: TensorRef | None,
    mask: TensorRef | None,
) -> NodeEmission:
    attr = context.node.attribute[0]
    source = context.require_input(0)
    result = context.require_output(0)
    if (
        context.since_version < 12
        or len(context.node.attribute) != 1
        or attr.name != "seed"
        or attr.type != AttributeProto.INT
        or not attr.HasField("i")
        or not 0 <= attr.i < 2**32
    ):
        raise CompileError(
            f"Node `{context.label}`: seeded Dropout needs opset 12 or later and a single uint32 seed."
        )
    if source.elem_type not in FLOAT_TYPES or source.elem_type != result.elem_type:
        raise CompileError(
            f"Node `{context.label}`: expected matching floating-point data and output."
        )
    fixed_ratio = context.constant_input(1)
    if fixed_ratio is not None and not 0 <= fixed_ratio.item() < 1:
        raise CompileError(f"Node `{context.label}`: invalid Dropout ratio.")
    element = c_type(source.elem_type)
    probability = c_type(ratio.elem_type) if ratio else "float"
    name = kernel_name(context, "seeded", element, probability)
    engine = f"{context.prefix}_mt19937"
    init, draw, uniform = f"{engine}_seed", f"{engine}_next", f"{engine}_uniform"
    work = ScratchBuffer(f"{engine}_state", TensorProto.UINT32, 624)
    definition = _DROPOUT.substitute(
        name=name, element=element, ratio=probability, init=init, uniform=uniform
    )
    call = checked_call(
        context,
        name,
        [
            result.expr,
            mask.expr if mask else "NULL",
            source.expr,
            f"{source.elem_count}u",
            f"{ratio.expr}[0]" if ratio else "0.5f",
            f"{mode.expr}[0]",
            f"{attr.i}u",
            work.symbol,
        ],
    )
    return NodeEmission(
        functions=(
            CFunction(init, _SEED.substitute(name=init)),
            CFunction(draw, _NEXT.substitute(name=draw)),
            CFunction(uniform, _UNIFORM.substitute(name=uniform, next=draw)),
            CFunction(name, definition),
        ),
        statements=(call,),
        scratch=(work,),
    )
