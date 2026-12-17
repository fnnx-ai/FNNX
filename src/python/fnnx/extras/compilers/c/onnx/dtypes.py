"""ONNX element types the C compiler supports, and the C types they are emitted as."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping
from dataclasses import dataclass

from onnx import NodeProto, TensorProto, TypeProto, helper

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.string_view import StringView

# bool becomes a byte holding 0/1 rather than C99's `_Bool`: every tensor buffer then has
# an explicit, fixed-width layout that is identical across compilers and ABIs.
C_TYPES: dict[int, str] = {
    TensorProto.FLOAT: "float",
    TensorProto.DOUBLE: "double",
    TensorProto.INT8: "int8_t",
    TensorProto.INT16: "int16_t",
    TensorProto.INT32: "int32_t",
    TensorProto.INT64: "int64_t",
    TensorProto.UINT8: "uint8_t",
    TensorProto.UINT16: "uint16_t",
    TensorProto.UINT32: "uint32_t",
    TensorProto.UINT64: "uint64_t",
    TensorProto.BOOL: "uint8_t",
}


@dataclass(frozen=True)
class BinaryFormat:
    bits: int
    fraction: int
    bias: int
    largest: int
    has_infinity: bool = False
    unsigned_zero: bool = False


# Earlier ONNX releases either lack the type or expose a different numpy
# representation. Only register types whose raw storage round-trips by dtype name.
_FORMATS = {
    "FLOAT16": BinaryFormat(16, 10, 15, 0x7BFF, has_infinity=True),
    "BFLOAT16": BinaryFormat(16, 7, 127, 0x7F7F, has_infinity=True),
    "FLOAT8E4M3FN": BinaryFormat(8, 3, 7, 0x7E),
    "FLOAT8E4M3FNUZ": BinaryFormat(8, 3, 8, 0x7F, unsigned_zero=True),
    "FLOAT8E5M2": BinaryFormat(8, 2, 15, 0x7B, has_infinity=True),
    "FLOAT8E5M2FNUZ": BinaryFormat(8, 2, 16, 0x7F, unsigned_zero=True),
    "FLOAT4E2M1": BinaryFormat(4, 1, 1, 0x7),
    "FLOAT6E2M3": BinaryFormat(6, 3, 1, 0x1F),
    "FLOAT6E3M2": BinaryFormat(6, 2, 3, 0x1F),
}
BINARY_FORMATS: dict[int, BinaryFormat] = {
    code: fmt
    for name, fmt in _FORMATS.items()
    if (code := getattr(TensorProto, name, None)) is not None
    and helper.tensor_dtype_to_np_dtype(code).name.startswith(("float", "bfloat"))
    and helper.tensor_dtype_to_np_dtype(code).itemsize == (fmt.bits + 7) // 8
}

# Sub-byte elements use a byte each in memory, like numpy_helper.to_array.
SUBBYTE_INTS: dict[int, tuple[int, bool]] = {
    code: (width, signed)
    for width in (2, 4)
    for signed in (True, False)
    if (code := getattr(TensorProto, f"{'' if signed else 'U'}INT{width}", None))
    is not None
    and helper.tensor_dtype_to_np_dtype(code).name.endswith(str(width))
}

# These C types carry the encoding only. Using them directly for arithmetic
# would silently treat a floating-point operand as an unsigned integer.
STORAGE_TYPES = {
    code: "uint16_t" if fmt.bits == 16 else "uint8_t"
    for code, fmt in BINARY_FORMATS.items()
} | dict.fromkeys(SUBBYTE_INTS, "uint8_t")
# E8M0 stores only an unsigned exponent. It can act as a scale in
# QuantizeLinear and DequantizeLinear, never as the quantized grid.
E8M0: int | None = getattr(TensorProto, "FLOAT8E8M0", None)
if E8M0 is not None and helper.tensor_dtype_to_np_dtype(E8M0).name.startswith(
    "float8_e8m0"
):
    STORAGE_TYPES[E8M0] = "uint8_t"

_STORAGE_OPS = frozenset(
    {
        "BitCast",
        "Cast",
        "CastLike",
        "Concat",
        "DequantizeLinear",
        "Expand",
        "Flatten",
        "Gather",
        "GatherElements",
        "Identity",
        "If",
        "Loop",
        "OptionalGetElement",
        "QLinearMatMul",
        "QuantizeLinear",
        "Reshape",
        "Scan",
        "Shape",
        "Size",
        "Slice",
        "Split",
        "Squeeze",
        "Tile",
        "Transpose",
        "Unsqueeze",
        "Where",
    }
)


HALF_TYPES = frozenset(t for t, fmt in BINARY_FORMATS.items() if fmt.bits == 16)
POINTWISE_FORMATS = {
    op: HALF_TYPES
    for op in (
        "Abs",
        "Add",
        "Celu",
        "Div",
        "Elu",
        "Equal",
        "Greater",
        "GreaterOrEqual",
        "Less",
        "LessOrEqual",
        "Max",
        "Min",
        "Mod",
        "Mul",
        "Neg",
        "Relu",
        "Sigmoid",
        "Sub",
    )
}
POINTWISE_FORMATS.update(
    IsInf=frozenset(BINARY_FORMATS), IsNaN=frozenset(BINARY_FORMATS)
)


_REDUCED_FORMATS = {
    **POINTWISE_FORMATS,
    "Attention": HALF_TYPES,
    "Bernoulli": HALF_TYPES,
    "CausalConvWithState": HALF_TYPES,
    "Compress": HALF_TYPES,
    "Conv": HALF_TYPES,
    "DepthToSpace": HALF_TYPES,
    "Einsum": HALF_TYPES,
    "LinearAttention": HALF_TYPES,
    "MatMul": HALF_TYPES,
    "Multinomial": HALF_TYPES,
    "OneHot": HALF_TYPES,
    "Pad": HALF_TYPES,
    "RandomNormal": HALF_TYPES,
    "RandomNormalLike": HALF_TYPES,
    "RandomUniform": HALF_TYPES,
    "RandomUniformLike": HALF_TYPES,
    "Range": HALF_TYPES,
    "ReduceMax": HALF_TYPES,
    "ReduceMin": HALF_TYPES,
    "ReverseSequence": HALF_TYPES,
    "Softmax": HALF_TYPES,
    "SpaceToDepth": HALF_TYPES,
    "SwiGLU": HALF_TYPES,
    "Swish": HALF_TYPES,
    "Unique": HALF_TYPES,
}


_STRING_OPS = frozenset(
    {
        "Concat",
        "Equal",
        "Expand",
        "Flatten",
        "Gather",
        "GatherElements",
        "Reshape",
        "Shape",
        "Size",
        "Slice",
        "Split",
        "RandomNormalLike",
        "RandomUniformLike",
        "RegexFullMatch",
        "StringConcat",
        "StringSplit",
        "StringNormalizer",
        "Squeeze",
        "Tile",
        "Transpose",
        "Unsqueeze",
        "Where",
    }
)


def supports_storage(node: NodeProto, types: Mapping[str, TypeProto]) -> bool:
    standard = node.domain in ("", "ai.onnx")
    raw = standard and node.op_type in _STORAGE_OPS
    string_encoder = node.domain == "ai.onnx.ml" and node.op_type in {
        "LabelEncoder",
        "OneHotEncoder",
    }
    allowed = _REDUCED_FORMATS.get(node.op_type, ()) if standard else ()
    for name in (*node.input, *node.output):
        if name in types:
            elem_type = types[name].tensor_type.elem_type
            if elem_type == TensorProto.STRING and not (
                (standard and node.op_type in _STRING_OPS)
                or (
                    node.domain == "ai.onnx.ml"
                    and node.op_type in {"DictVectorizer", "CastMap", "CategoryMapper"}
                )
                or (string_encoder and name in node.input)
            ):
                return False
            if elem_type in STORAGE_TYPES and not raw and elem_type not in allowed:
                return False
    return True


# The floating-point element types: the ones whose kernels have to reckon with NaN and
# signed zero, and whose arithmetic differs from the integer families'.
FLOAT_TYPES = frozenset({TensorProto.FLOAT, TensorProto.DOUBLE})

# The unsigned integer element types. A kernel branching on `value < 0` is not merely dead
# code for these — it is a `-Wtype-limits` diagnostic, which the artifact's `-Werror` build
# contract turns into a failure — so their kernels drop the negative branch instead.
UNSIGNED_TYPES = frozenset(
    {
        TensorProto.UINT8,
        TensorProto.UINT16,
        TensorProto.UINT32,
        TensorProto.UINT64,
    }
)


def element_type_name(elem_type: int) -> str:
    try:
        return str(TensorProto.DataType.Name(elem_type))
    except ValueError:
        return f"UNKNOWN({elem_type})"


def is_supported(elem_type: int) -> bool:
    return (
        elem_type == TensorProto.STRING
        or elem_type in C_TYPES
        or elem_type in STORAGE_TYPES
    )


def numpy_dtype_name(elem_type: int) -> str:
    """The numpy name (`float32`, `bool`, ...) callers bind this element type to."""
    return helper.tensor_dtype_to_np_dtype(elem_type).name


def element_size(elem_type: int) -> int:
    if elem_type == TensorProto.STRING:
        return ctypes.sizeof(StringView)
    return helper.tensor_dtype_to_np_dtype(elem_type).itemsize


def element_bits(elem_type: int) -> int:
    """The ONNX bit width, which can be smaller than its byte-aligned storage."""
    if elem_type in SUBBYTE_INTS:
        return SUBBYTE_INTS[elem_type][0]
    if elem_type in BINARY_FORMATS:
        return BINARY_FORMATS[elem_type].bits
    return 8 * element_size(elem_type)


def c_type(elem_type: int) -> str:
    if elem_type == TensorProto.STRING:
        return "fnnx_string_view"
    if elem_type in STORAGE_TYPES:
        return STORAGE_TYPES[elem_type]
    try:
        return C_TYPES[elem_type]
    except KeyError:
        raise CompileError(
            f"Element type `{element_type_name(elem_type)}` is not supported by the C "
            f"compiler; supported types are "
            f"{', '.join(sorted(element_type_name(t) for t in (*C_TYPES, *STORAGE_TYPES)))}."
        ) from None
