from __future__ import annotations

from onnx import TensorProto, defs

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.kernels import NodeContext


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
