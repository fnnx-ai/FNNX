"""Stateless optimizer steps. Parameters, gradients and histories are caller tensors."""

from __future__ import annotations

import math
from dataclasses import dataclass
from string import Template

from onnx import AttributeProto, TensorProto, defs

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import FLOAT_TYPES, c_type
from fnnx.extras.compilers.c.onnx.emit import INVALID_ARGUMENT_STATUS, scalar_literal
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    NodeContext,
    NodeEmission,
    TensorRef,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.loader import OPTIMIZER_DOMAIN
from fnnx.extras.compilers.c.onnx.ops.axes import (
    call_kernel,
    kernel_name,
    verify_same_shape,
)
from fnnx.extras.compilers.c.onnx.ops.broadcast import math_suffix


@dataclass(frozen=True)
class _Step:
    states: tuple[str, ...]
    attributes: tuple[str, ...]
    setup: str
    update: str


_STEPS = {
    "Adagrad": _Step(
        ("h",),
        ("decay_factor", "epsilon"),
        "    rate /= 1.0 + (double)step * decay_factor;",
        """        const $element square = h[i] + gradient * gradient;
        next_h[i] = square;
        next_x[i] = ($element)(x[i] - rate * gradient / (sqrt$f(square) + epsilon));""",
    ),
    "Momentum": _Step(
        ("v",),
        ("alpha", "beta"),
        "    if (step == 0) beta = 1;",
        """        const $element velocity = alpha * v[i] + beta * gradient;
        next_v[i] = velocity;
        next_x[i] = ($element)(x[i] - rate
            * (nesterov ? gradient + alpha * velocity : velocity));""",
    ),
    "Adam": _Step(
        ("v", "h"),
        ("alpha", "beta", "epsilon", "norm_coefficient_post"),
        """    if (step > 0) {
        rate *= sqrt(1.0 - pow(beta, (double)step))
              / (1.0 - pow(alpha, (double)step));
    }""",
        """        const $element velocity = alpha * v[i] + (1 - alpha) * gradient;
        const $element square = beta * h[i] + (1 - beta) * (gradient * gradient);
        const $element direction = velocity / (sqrt$f(square) + epsilon);
        next_v[i] = velocity;
        next_h[i] = square;
        next_x[i] = ($element)((1 - norm_coefficient_post) * (x[i] - rate * direction));""",
    ),
}
_TEMPLATE = Template("""static void $name(
$parameters)
{
    size_t i;
$setup
    for (i = 0; i < count; ++i) {
        const $element gradient = norm_coefficient * x[i] + g[i];
$update
    }
}""")


def _coefficients(context: NodeContext, rule: _Step) -> dict[str, float]:
    op = context.node.op_type
    schema = defs.get_schema(op, context.since_version, context.domain)
    seen: set[str] = set()
    for attr in context.node.attribute:
        mode = attr.name == "mode"
        if (
            attr.name not in schema.attributes
            or attr.name in seen
            or attr.type != (AttributeProto.STRING if mode else AttributeProto.FLOAT)
            or not attr.HasField("s" if mode else "f")
        ):
            raise CompileError(
                f"Node `{context.label}`: invalid {op} attribute `{attr.name}`."
            )
        if attr.name == "mode" and attr.s not in (b"standard", b"nesterov"):
            raise CompileError(f"Node `{context.label}`: unsupported momentum mode.")
        seen.add(attr.name)
    if any(
        attr.required and name not in seen for name, attr in schema.attributes.items()
    ):
        raise CompileError(f"Node `{context.label}`: missing required {op} attribute.")
    coefficients = {
        name: context.float_attribute(name)
        for name in ("norm_coefficient", *rule.attributes)
    }
    if (
        not all(math.isfinite(value) for value in coefficients.values())
        or coefficients.get("epsilon", 1.0) <= 0
        or coefficients.get("decay_factor", 0.0) < 0
        or (
            op == "Adam"
            and not all(0 <= coefficients[k] < 1 for k in ("alpha", "beta"))
        )
    ):
        raise CompileError(f"Node `{context.label}`: invalid {op} coefficients.")
    return coefficients


def _function(
    context: NodeContext, rule: _Step, dtype: int, coefficients: dict[str, float]
) -> CFunction:
    element = c_type(dtype)
    name = kernel_name(context, element)
    parameters = [
        *(f"{element}* next_{s}" for s in ("x", *rule.states)),
        *(f"const {element}* {s}" for s in ("x", "g", *rule.states)),
        "size_t count",
        "double rate",
        "int64_t step",
        # ONNX attributes stay float32 even for double-precision state.
        *(f"float {attr}" for attr in coefficients),
    ]
    if context.node.op_type == "Momentum":
        parameters.append("int nesterov")
    definition = _TEMPLATE.substitute(
        name=name,
        parameters=",\n".join(f"    {p}" for p in parameters),
        setup=rule.setup,
        element=element,
        update=Template(rule.update).substitute(element=element, f=math_suffix(dtype)),
    )
    return CFunction(name, definition)


def _validate_group(context: NodeContext, tensors: list[TensorRef]) -> None:
    first = tensors[0]
    for tensor in tensors:
        if tensor.elem_type != first.elem_type or tensor.elem_type not in FLOAT_TYPES:
            raise CompileError(
                f"Node `{context.label}`: each parameter, gradient and history group requires a single floating-point type."
            )
        verify_same_shape(context, first, tensor)


def _optimizer(context: NodeContext) -> NodeEmission:
    rule = _STEPS[context.node.op_type]
    coefficients = _coefficients(context, rule)
    rate = context.require_input(0)
    step = context.require_input(1)
    if (
        rate.shape
        or step.shape
        or rate.elem_type not in FLOAT_TYPES
        or step.elem_type != TensorProto.INT64
    ):
        raise CompileError(
            f"Node `{context.label}`: expected a scalar floating-point rate and scalar INT64 step."
        )
    statements = [
        f"if ({step.expr}[0] < 0) return {context.prefix.upper()}_{INVALID_ARGUMENT_STATUS};"
    ]
    functions: dict[int, CFunction] = {}
    # ONNX groups tensors by role, e.g. X1, X2, G1, G2, V1, V2.
    count = (len(context.inputs) - 2) // (2 + len(rule.states))
    for group in range(count):
        inputs = [
            context.require_input(i)
            for i in range(2 + group, len(context.inputs), count)
        ]
        outputs = [
            context.require_output(i) for i in range(group, len(context.outputs), count)
        ]
        _validate_group(context, inputs + outputs)
        dtype = inputs[0].elem_type
        if dtype not in functions:
            functions[dtype] = _function(context, rule, dtype, coefficients)
        arguments = [
            *(ref.expr for ref in outputs),
            *(ref.expr for ref in inputs),
            f"{inputs[0].elem_count}u",
            f"{rate.expr}[0]",
            f"{step.expr}[0]",
            *(
                scalar_literal(value, TensorProto.FLOAT)
                for value in coefficients.values()
            ),
        ]
        if context.node.op_type == "Momentum":
            arguments.append(
                "1" if context.string_attribute("mode") == "nesterov" else "0"
            )
        statements.append(call_kernel(functions[dtype].name, arguments))
    return NodeEmission(
        functions=tuple(functions.values()), statements=tuple(statements)
    )


for _op in _STEPS:
    register_kernel(OPTIMIZER_DOMAIN, _op, (1,), _optimizer)
