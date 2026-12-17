"""Checked sizing and execution of stateless tensor maps over borrowed inputs."""

from __future__ import annotations

from string import Template

from fnnx.extras.compilers.c.onnx.dtypes import c_type
from fnnx.extras.compilers.c.onnx.loop_slices import slice_code
from fnnx.extras.compilers.c.onnx.sequence_views import SequenceViewSpec


_KERNEL = Template("""\
static int $symbol(fnnx_sequence_buffer* out, size_t count, const fnnx_sequence_view* prefix,
                   const fnnx_sequence_view* left$rhs)
{
    size_t i, dims = 0, elements = 0;
    size_t base = prefix ? prefix->count : 0;
    int write, execute;
    if (!out || count > SIZE_MAX / sizeof(*out->items) - base) return 1;
    execute = out->items || out->shapes || out->data;
    if (execute && (!out->items || base + count > out->item_capacity)) return 1;
    for (write = 0; write <= execute; ++write) {
        dims = elements = 0;
        if (write && base) memcpy(out->items, prefix->items, base * sizeof(*out->items));
        for (i = 0; i < count; ++i) {
            const fnnx_tensor_view* a = left->items + $left_index;
            $right
            size_t k, rank = $rank, n = 1;
            $rank_guard
            $window
            if (rank > SIZE_MAX / sizeof(int64_t) - dims) return 1;
            if (execute && (dims + rank > out->shape_capacity || (rank && !out->shapes))) return 1;
            for (k = 0; k < rank; ++k) {
                $extent
                $shape_guard
                if (width && n > SIZE_MAX / width) return 1;
                n *= width;
                if (write) out->shapes[dims + k] = (int64_t)width;
            }
            if (n > SIZE_MAX / sizeof($dtype) - elements) return 1;
            if (execute && (elements + n > out->element_capacity || (n && !out->data))) return 1;
            if (write) {
                $dtype* dst;
                dst = n ? ($dtype*)out->data + elements : NULL;
                out->items[base + i].shape = rank ? out->shapes + dims : NULL;
                out->items[base + i].rank = rank;
                out->items[base + i].data = dst;
                $compute
            }
            dims += rank;
            elements += n;
        }
    }
    out->count = base + count;
    out->dims = dims;
    out->elements = elements;
    return 0;
}""")


_EXTENT = """size_t x = k < rank - a->rank ? 1u : (size_t)a->shape[k - (rank - a->rank)];
            size_t y = k < rank - b->rank ? 1u : (size_t)b->shape[k - (rank - b->rank)];
            size_t width = x == 1u ? y : x;
            if (x != y && x != 1u && y != 1u) return 1;"""


_BINARY = Template("""for (size_t j = 0; j < n; ++j) {
                size_t index = j, ia = 0, ib = 0, sa = 1, sb = 1;
                for (k = rank; k > 0; --k) {
                    size_t back = rank - k;
                    size_t width = (size_t)out->shapes[dims + k - 1];
                    size_t coord = index % width;
                    index /= width;
                    if (back < a->rank) {
                        size_t size = (size_t)a->shape[a->rank - 1 - back];
                        if (size != 1) ia += coord * sa;
                        sa *= size;
                    }
                    if (back < b->rank) {
                        size_t size = (size_t)b->shape[b->rank - 1 - back];
                        if (size != 1) ib += coord * sb;
                        sb *= size;
                    }
                }
                dst[j] = ((const $dtype*)a->data)[ia] $op ((const $dtype*)b->data)[ib];
            }""")


def map_kernel(
    symbol: str, target: SequenceViewSpec, inputs: tuple[SequenceViewSpec, ...]
) -> str:
    action = target.action
    assert action is not None
    dtype = c_type(target.dtype)
    rank_guard = shape_guard = ""
    if target.shape is not None:
        rank_guard = f"if (rank != {len(target.shape)}u) return 1;"
        shape_guard = "\n            ".join(
            f"if (k == {k}u && width != {size}u) return 1;"
            for k, size in enumerate(target.shape)
            if size is not None
        )
    rhs = right = ""
    window = ""
    if action.window is not None:
        rank = "a->rank"
        window, compute = slice_code(action.window, dtype)
        extent = "size_t width = k == axis ? length : (size_t)a->shape[k];"
    elif action.op == "Identity":
        rank = "a->rank"
        extent = "size_t width = (size_t)a->shape[k];"
        compute = "if (n) memcpy(dst, a->data, n * sizeof(*dst));"
    elif action.op == "Shape":
        rank = "1u"
        extent = "size_t width = a->rank;"
        compute = "if (n) memcpy(dst, a->shape, n * sizeof(*dst));"
    else:
        rhs = ", const fnnx_sequence_view* right"
        index = "0" if inputs[1].singleton else "i"
        right = f"const fnnx_tensor_view* b = right->items + {index};"
        rank = "a->rank > b->rank ? a->rank : b->rank"
        extent = _EXTENT
        ops = {"Add": "+", "Sub": "-", "Mul": "*", "Div": "/"}
        compute = _BINARY.substitute(dtype=dtype, op=ops[action.op])
    return _KERNEL.substitute(
        symbol=symbol,
        rhs=rhs,
        left_index="0" if inputs[0].singleton else "i",
        right=right,
        rank=rank,
        rank_guard=rank_guard,
        window=window,
        extent=extent,
        shape_guard=shape_guard,
        dtype=dtype,
        compute=compute,
    )
