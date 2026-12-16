"""One-axis slice bounds expressed as a constant or iteration plus a fixed offset."""

from __future__ import annotations

from dataclasses import dataclass, replace
from string import Template

from onnx import NodeProto, TensorProto
from onnx.numpy_helper import to_array

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.emit import scalar_literal


@dataclass(frozen=True)
class Index:
    offset: int = 0
    varying: bool = True
    vector: bool = False

    def assign(self, name: str) -> str:
        value = scalar_literal(self.offset, TensorProto.INT64)
        if not self.varying:
            return f"int64_t {name} = {value};"
        check = ""
        if self.offset > 0:
            check = (
                f"const uint64_t {name}_index = i;\n            "
                f"if ({name}_index > (uint64_t)(INT64_MAX - {value})) return 1;\n            "
            )
        return f"{check}int64_t {name} = (int64_t)i + {value};"


@dataclass(frozen=True)
class Slice:
    start: Index
    end: Index
    axis: int
    step: int


def constant_index(tensor: TensorProto) -> Index | None:
    if tensor.data_type != TensorProto.INT64 or list(tensor.dims) not in ([], [1]):
        return None
    return Index(int(to_array(tensor).item()), False, bool(tensor.dims))


def derive_index(node: NodeProto, known: dict[str, Index]) -> Index | None:
    if len(node.input) != 2 or not all(n in known for n in node.input):
        return None
    left, right = (known[n] for n in node.input)
    if node.op_type == "Unsqueeze":
        if left.vector or right.varying or right.offset not in (0, -1):
            raise CompileError("Invalid Loop axis for a scalar Unsqueeze.")
        return replace(left, vector=True)
    if node.op_type not in {"Add", "Sub"}:
        return None
    if node.op_type == "Add" and right.varying:
        left, right = right, left
    if right.varying or (left.varying and left.offset):
        raise CompileError(
            "Loop slices require a single offset from the iteration index."
        )
    bias = left.offset + (right.offset if node.op_type == "Add" else -right.offset)
    if not -(1 << 63) <= bias < 1 << 63:
        raise CompileError("Loop slice offset overflows int64.")
    return Index(bias, left.varying, left.vector or right.vector)


def slice_window(node: NodeProto, known: dict[str, Index]) -> Slice:
    if not 3 <= len(node.input) <= 5:
        raise CompileError("Invalid Loop Slice arity.")
    args = list(node.input) + [""] * (5 - len(node.input))
    start, end = known.get(args[1]), known.get(args[2])
    if not start or not end or not start.vector or not end.vector:
        raise CompileError("Loop slices require one-element int64 bounds.")
    axis = known.get(args[3]) if args[3] else Index(0, False, True)
    step = known.get(args[4]) if args[4] else Index(1, False, True)
    if (
        not axis
        or axis.varying
        or not axis.vector
        or not step
        or step.varying
        or not step.vector
        or not step.offset
    ):
        raise CompileError("Loop slices require a fixed axis and nonzero stride.")
    return Slice(start, end, axis.offset, step.offset)


_BOUNDS = Template("""if (rank < $required) return 1;
            size_t axis = $axis;
            int64_t size = a->shape[axis];
            $start
            $end
            const uint64_t stride = UINT64_C($stride);
            if (first < 0) first += size;
            if (last < 0) last += size;
            if (first < 0) first = 0;
            if (last < 0) last = $minimum;
            if (first >= size) first = $maximum;
            if (last >= size) last = $maximum;
            int64_t span = $span;
            size_t length = span > 0 ? 1u + (size_t)((uint64_t)(span - 1) / stride) : 0u;""")


_COPY = Template("""if (n) {
                    size_t inner = 1;
                    for (k = axis + 1; k < rank; ++k) inner *= (size_t)a->shape[k];
                    for (size_t j = 0; j < n; ++j) {
                        size_t block = j / inner;
                        size_t pos = (size_t)first $sign (size_t)((block % length) * stride);
                        size_t source = ((block / length) * (size_t)size + pos) * inner + j % inner;
                        dst[j] = ((const $dtype*)a->data)[source];
                    }
                }""")


def slice_code(window: Slice, dtype: str) -> tuple[str, str]:
    reverse = window.step < 0
    axis = window.axis
    bounds = _BOUNDS.substitute(
        required=f"{axis + 1 if axis >= 0 else -axis}u",
        axis=f"{axis}u" if axis >= 0 else f"rank - {-axis}u",
        start=window.start.assign("first"),
        end=window.end.assign("last"),
        stride=abs(window.step),
        minimum="-1" if reverse else "0",
        maximum="size - 1" if reverse else "size",
        span="first - last" if reverse else "last - first",
    )
    return bounds, _COPY.substitute(dtype=dtype, sign="-" if reverse else "+")
