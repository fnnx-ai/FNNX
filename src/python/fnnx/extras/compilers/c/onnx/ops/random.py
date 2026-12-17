"""ONNX sampling kernels driven by the caller's uniform draws."""

from __future__ import annotations

import math
from string import Template

import numpy as np
from onnx import TensorProto, defs, helper

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import (
    c_type,
    element_type_name,
    numpy_dtype_name,
)
from fnnx.extras.compilers.c.onnx.emit import scalar_literal
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    ScratchBuffer,
    TensorRef,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.ops.axes import (
    checked_call,
    kernel_name,
    verify_shape,
)
from fnnx.extras.compilers.c.onnx.ops.low_precision import Conversions

_UNIFORM = Template("""\
    size_t i;
    for (i = 0; i < count; ++i) {
        const double u = rng->uniform(rng->state, seed, i);
        if (!(u >= 0.0 && u < 1.0)) return 1;
        const double x = low * (1.0 - u) + high * u;
        const double value = x < first ? first : (x > last ? last : x);
        out[i] = $write;
    }""")

_NORMAL = Template("""\
    size_t i;
    for (i = 0; i < count; i += 2) {
        const double u = rng->uniform(rng->state, seed, i);
        if (!(u >= 0.0 && u < 1.0)) return 1;
        const double v = rng->uniform(rng->state, seed, i + 1);
        if (!(v >= 0.0 && v < 1.0)) return 1;
        /* Paired Box-Muller. Using 1-u avoids log(0) for a zero draw. */
        const double radius = scale * sqrt(-2.0 * log1p(-u));
        const double theta = 6.28318530717958647693 * v;
        double value = mean + radius * cos(theta);
        out[i] = $write;
        if (i + 1 < count) {
            value = mean + radius * sin(theta);
            out[i + 1] = $write;
        }
    }""")

_BERNOULLI = Template("""\
    size_t i;
    for (i = 0; i < count; ++i) {
        const double probability = $read;
        if (!(probability >= 0.0 && probability <= 1.0)) return 1;
        const double u = rng->uniform(rng->state, seed, i);
        if (!(u >= 0.0 && u < 1.0)) return 1;
        const int value = u < probability;
        out[i] = $write;
    }""")

_MULTINOMIAL = Template("""\
    size_t row, j, i = 0;
    for (row = 0; row < rows; ++row) {
        double largest = -INFINITY, sum = 0.0;
        for (j = 0; j < classes; ++j) {
            const double x = $read;
            if (isnan(x) || x == INFINITY) return 1;
            if (x > largest) largest = x;
            cdf[j] = x;
        }
        if (!isfinite(largest)) return 1;
        for (j = 0; j < classes; ++j) {
            /* A subtraction of opposite-sign finite logits can overflow. */
            sum += cdf[j] < 0 && largest > 0
                ? exp(cdf[j]) * exp(-largest) : exp(cdf[j] - largest);
            cdf[j] = sum;
        }
        for (j = 0; j < samples; ++j) {
            const double u = rng->uniform(rng->state, seed, i);
            if (!(u >= 0.0 && u < 1.0)) return 1;
            const double target = u * sum;
            size_t lo = 0, hi = classes - 1;
            while (lo < hi) {
                const size_t mid = lo + (hi - lo) / 2;
                if (cdf[mid] <= target) lo = mid + 1;
                else hi = mid;
            }
            out[i++] = ($element)lo;
        }
    }""")


def _signature(context: NodeContext) -> tuple[TensorRef | None, TensorRef]:
    op = context.node.op_type
    schema = defs.get_schema(op, context.since_version)
    attributes = {a.name: a.type for a in context.node.attribute}
    rules = schema.attributes
    if (
        len(context.inputs) != len(schema.inputs)
        or len(context.outputs) != 1
        or len(attributes) != len(context.node.attribute)
        or any(k not in rules or rules[k].type != t for k, t in attributes.items())
        or any(rule.required and k not in attributes for k, rule in rules.items())
    ):
        raise CompileError(
            f"Node `{context.label}`: invalid {op} signature or attributes."
        )
    source = context.require_input(0) if context.inputs else None
    result = context.require_output(0)
    if source is not None:
        if (
            f"tensor({element_type_name(source.elem_type).lower()})"
            not in schema.inputs[0].types
        ):
            raise CompileError(f"Node `{context.label}`: invalid {op} input type.")
        dtype = context.attribute("dtype", source.elem_type)
        shape = source.shape
        if op == "Multinomial":
            dtype = context.int_attribute("dtype")
            samples = context.int_attribute("sample_size")
            if len(shape) != 2 or not shape[1] or samples < 0:
                raise CompileError(
                    f"Node `{context.label}`: invalid Multinomial dimensions."
                )
            if dtype == TensorProto.INT32 and shape[1] > 2**31:
                raise CompileError(
                    f"Node `{context.label}`: class index exceeds int32."
                )
            shape = (shape[0], samples)
    else:
        dtype = context.int_attribute("dtype")
        shape = tuple(context.attribute("shape", ()))
    if (
        dtype != result.elem_type
        or f"tensor({element_type_name(dtype).lower()})" not in schema.outputs[0].types
    ):
        raise CompileError(f"Node `{context.label}`: invalid {op} output dtype.")
    verify_shape(context, result, shape)
    return source, result


def _uniform_limits(context: NodeContext, dtype: int) -> tuple[float, ...]:
    low, high = context.float_attribute("low"), context.float_attribute("high")
    if not math.isfinite(low) or not math.isfinite(high) or low >= high:
        raise CompileError(f"Node `{context.label}` requires finite low < high.")
    # Rounding to the output format must not move a sample outside [low, high).
    cast = helper.tensor_dtype_to_np_dtype(dtype).type
    with np.errstate(over="ignore", under="ignore"):
        first, last = cast(low), cast(high)
        if float(first) < low:
            first = np.nextafter(first, cast(math.inf))
        if float(last) >= high:
            last = np.nextafter(last, cast(-math.inf))
    if float(first) > float(last):
        raise CompileError(f"Node `{context.label}`: empty representable interval.")
    return low, high, float(first), float(last)


def _random(context: NodeContext) -> NodeEmission:
    source, result = _signature(context)
    op = context.node.op_type
    seed = context.attribute("seed", None)
    if seed is not None and not math.isfinite(seed):
        raise CompileError(f"Node `{context.label}`: seed must be finite.")
    seed_expr = (
        "NULL"
        if seed is None
        else "&(const float){" + scalar_literal(seed, TensorProto.FLOAT) + "}"
    )
    args = ["rng", seed_expr, result.expr]
    element = c_type(result.elem_type)
    params = f"const fnnx_rng* rng, const float* seed, {element}* out"
    types = [numpy_dtype_name(result.elem_type)]
    conversions = Conversions(context.prefix)
    scratch: tuple[ScratchBuffer, ...] = ()
    if op != "Multinomial":
        params += ", size_t count"
        args.append(str(result.elem_count))
    if source is not None and op in {"Bernoulli", "Multinomial"}:
        params += f", const {c_type(source.elem_type)}* input"
        args.append(source.expr)
        types.append(numpy_dtype_name(source.elem_type))
    name = kernel_name(context, *types)
    if op == "Multinomial":
        assert source is not None
        rows, classes = source.shape
        cdf = ScratchBuffer(f"{name}_cdf", TensorProto.DOUBLE, classes, call_local=True)
        scratch = (cdf,)
        params += ", size_t rows, size_t classes, size_t samples, double* cdf"
        args.extend([str(rows), str(classes), str(result.shape[1]), cdf.symbol])
        body = _MULTINOMIAL.substitute(
            read=conversions.read(source.elem_type, "input[row * classes + j]"),
            element=element,
        )
    else:
        write = conversions.write(result.elem_type, "value")
        if op == "Bernoulli":
            assert source is not None
            body = _BERNOULLI.substitute(
                read=conversions.read(source.elem_type, "input[i]"), write=write
            )
        elif op.startswith("RandomUniform"):
            params += ", double low, double high, double first, double last"
            args.extend(
                scalar_literal(v, TensorProto.DOUBLE)
                for v in _uniform_limits(context, result.elem_type)
            )
            body = _UNIFORM.substitute(write=write)
        else:
            mean, scale = (
                context.float_attribute("mean"),
                context.float_attribute("scale"),
            )
            if not math.isfinite(mean) or not math.isfinite(scale) or scale < 0:
                raise CompileError(
                    f"Node `{context.label}` requires a finite mean and nonnegative finite scale."
                )
            params += ", double mean, double scale"
            args.extend(scalar_literal(v, TensorProto.DOUBLE) for v in (mean, scale))
            if result.elem_type == TensorProto.FLOAT:
                write = "fabs(value) > 0x1.fffffep127 ? (value < 0 ? -INFINITY : INFINITY) : (float)value"
            body = _NORMAL.substitute(write=write)
    definition = f"static int {name}({params})\n{{\n{body}\n    return 0;\n}}"
    return NodeEmission(
        functions=(*conversions.helpers, CFunction(name, definition)),
        statements=(checked_call(context, name, args),),
        scratch=scratch,
        requires_rng=True,
    )


for _op in ("RandomNormal", "RandomNormalLike", "RandomUniform", "RandomUniformLike"):
    register_kernel("", _op, (1, 22), _random)
register_kernel("", "Bernoulli", (15, 22), _random)
register_kernel("", "Multinomial", (7, 22), _random)
