from __future__ import annotations

from dataclasses import replace

from onnx import TensorProto, defs

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.kernels import NodeContext, TensorRef

LEGACY_UNARY = frozenset(
    {"Abs", "Neg", "Clip", "Ceil", "Exp", "Floor", "Log", "Reciprocal", "Sqrt", "Tanh"}
)


def validate_legacy_math(context: NodeContext) -> None:
    """Check old arithmetic and recurrent signatures even without ONNX inference."""
    node = context.node
    schema = defs.get_schema(node.op_type, context.since_version, context.domain)
    label = f"Node `{context.label}` ({node.op_type}-{schema.since_version})"
    if not (
        schema.min_input <= len(node.input) <= schema.max_input
        and schema.min_output <= len(node.output) <= schema.max_output
        and any(node.output)
    ):
        raise CompileError(f"{label} has an invalid number of inputs or outputs.")
    attributes = schema.attributes
    seen: set[str] = set()
    for attr in node.attribute:
        rule = attributes.get(attr.name)
        if rule is None or rule.type != attr.type or attr.name in seen:
            raise CompileError(
                f"{label} has an invalid or repeated attribute `{attr.name}`."
            )
        seen.add(attr.name)
    types: dict[str, int] = {}
    for operands, parameters in (
        (context.inputs, schema.inputs),
        (context.outputs, schema.outputs),
    ):
        for i, operand in enumerate(operands):
            # For a variadic signature the last parameter describes every remaining input.
            parameter = parameters[min(i, len(parameters) - 1)]
            if operand is None:
                if parameter.option != defs.OpSchema.FormalParameterOption.Optional:
                    raise CompileError(f"{label} requires `{parameter.name}`.")
                continue
            dtype = operand.elem_type
            tensor = f"tensor({TensorProto.DataType.Name(dtype).lower()})"
            if (
                tensor not in parameter.types
                or types.setdefault(parameter.type_str, dtype) != dtype
            ):
                raise CompileError(
                    f"{label} cannot use {tensor} for `{parameter.name}`."
                )


def right_operand(context: NodeContext) -> TensorRef:
    right = context.require_input(1)
    if context.since_version >= 7:
        return right
    validate_legacy_math(context)
    left = context.require_input(0)
    if left.shape != context.require_output(0).shape:
        raise CompileError(
            f"Node `{context.label}`: legacy broadcasting must preserve the left shape."
        )
    broadcast = context.int_attribute("broadcast")
    if broadcast not in (0, 1):
        raise CompileError(f"Node `{context.label}`: broadcast must be 0 or 1.")
    if not broadcast:
        if left.shape != right.shape:
            raise CompileError(
                f"Node `{context.label}`: unequal shapes with broadcasting disabled."
            )
        return right
    # Legacy axis alignment can leave trailing dimensions to repeat over.
    spare = len(left.shape) - len(right.shape)
    axis = int(context.attribute("axis", spare))
    if not 0 <= axis <= spare:
        raise CompileError(f"Node `{context.label}`: invalid broadcast axis {axis}.")
    # Before NumPy-style broadcasting, a nonscalar RHS had to match a
    # contiguous span exactly. Singleton dimensions could not expand.
    if (
        right.elem_count != 1
        and right.shape != left.shape[axis : axis + len(right.shape)]
    ):
        raise CompileError(
            f"Node `{context.label}`: invalid legacy broadcast shape {right.shape}."
        )
    return replace(right, shape=right.shape + (1,) * (spare - axis))
