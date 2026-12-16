"""NonMaxSuppression with one statically reserved flag per box."""

from __future__ import annotations

from string import Template

from onnx import TensorProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    ScratchBuffer,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.axes import checked_call, kernel_name

_OVERLAP = Template("""\
static int $name(const float* a, const float* b, int center, float threshold)
{
    float intersection = 1.0f, area_a = 1.0f, area_b = 1.0f;
    int d;
    for (d = 0; d < 2; ++d) {
        const float a0 = center ? a[d] - a[d + 2] * 0.5f : fminf(a[d], a[d + 2]);
        const float a1 = center ? a[d] + a[d + 2] * 0.5f : fmaxf(a[d], a[d + 2]);
        const float b0 = center ? b[d] - b[d + 2] * 0.5f : fminf(b[d], b[d + 2]);
        const float b1 = center ? b[d] + b[d + 2] * 0.5f : fmaxf(b[d], b[d + 2]);
        const float overlap = fminf(a1, b1) - fmaxf(a0, b0);
        if (overlap <= 0.0f) return 0;
        intersection *= overlap;
        area_a *= a1 - a0;
        area_b *= b1 - b0;
    }
    const float combined = area_a + area_b - intersection;
    return combined > 0.0f && intersection / combined > threshold;
}""")

_NMS = Template("""\
static int $name(int64_t* out, const float* boxes, const float* scores,
                 const int64_t* limit, const float* iou, const float* threshold,
                 size_t batches, size_t classes, size_t n, int center,
                 size_t capacity, size_t* length, uint8_t* active)
{
    const int64_t maximum = limit ? *limit : 0;
    const float cutoff = iou ? *iou : 0.0f;
    size_t b, c, i, count = 0;
    if (!(cutoff >= 0.0f && cutoff <= 1.0f)) return 1;
    for (b = 0; b < batches && n && maximum > 0; ++b) {
        const float* batch = boxes + b * n * 4;
        for (c = 0; c < classes; ++c) {
            const float* score = scores + (b * classes + c) * n;
            int64_t selected = 0;
            for (i = 0; i < n; ++i) active[i] = !threshold || score[i] > *threshold;
            while (selected < maximum) {
                size_t best = n;
                for (i = 0; i < n; ++i) {
                    if (active[i] && (best == n || score[i] > score[best])) best = i;
                }
                if (best == n) break;
                if (count >= capacity) return 1;
                out[count * 3] = (int64_t)b;
                out[count * 3 + 1] = (int64_t)c;
                out[count * 3 + 2] = (int64_t)best;
                ++count;
                ++selected;
                active[best] = 0;
                for (i = 0; i < n; ++i) {
                    if (active[i] && $overlap(batch + i * 4, batch + best * 4, center, cutoff)) {
                        active[i] = 0;
                    }
                }
            }
        }
    }
    if (length) *length = count;
    return !length && count != capacity;
}""")


def _nms(context: NodeContext) -> NodeEmission:
    boxes = context.require_input(0)
    scores = context.require_input(1)
    result = context.require_output(0)
    center = context.int_attribute("center_point_box")
    if (
        center not in (0, 1)
        or boxes.elem_type != TensorProto.FLOAT
        or scores.elem_type != TensorProto.FLOAT
    ):
        raise CompileError(
            f"Node `{context.label}`: NonMaxSuppression requires float boxes and scores, center_point_box 0 or 1."
        )
    name = kernel_name(context)
    overlap = f"{name}_overlap"
    active = f"{name}_active"
    args = [result.expr, boxes.expr, scores.expr]
    for index, dtype in enumerate(
        (TensorProto.INT64, TensorProto.FLOAT, TensorProto.FLOAT), start=2
    ):
        operand = context.optional_input(index)
        if operand is not None and (
            operand.shape not in ((), (1,)) or operand.elem_type != dtype
        ):
            raise CompileError(
                f"Node `{context.label}`: invalid scalar NonMaxSuppression input {index}."
            )
        args.append(operand.expr if operand else "NULL")
    args.extend(
        [
            *(str(size) for size in scores.shape),
            str(center),
            str(result.shape[0]),
            result.length_expr or "NULL",
            active,
        ]
    )
    return NodeEmission(
        functions=(
            CFunction(overlap, _OVERLAP.substitute(name=overlap)),
            CFunction(name, _NMS.substitute(name=name, overlap=overlap)),
        ),
        statements=(checked_call(context, name, args),),
        scratch=(ScratchBuffer(active, TensorProto.UINT8, boxes.shape[1]),),
    )


register_kernel("", "NonMaxSuppression", (10, 11), _nms)
