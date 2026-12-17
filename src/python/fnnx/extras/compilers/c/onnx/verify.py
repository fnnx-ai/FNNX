"""Verification that a prepared graph is fully static and uses only supported types."""

from __future__ import annotations

import math
from collections.abc import Container, Mapping

from onnx import GraphProto, ModelProto, NodeProto, TensorProto, TypeProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import (
    STORAGE_TYPES,
    element_type_name,
    is_supported,
    supports_storage,
)
from fnnx.extras.compilers.c.onnx.folding import outer_scope_names
from fnnx.extras.compilers.c.onnx.loader import (
    ML_DOMAIN,
    display_domain,
    normalize_domain,
)
from fnnx.extras.compilers.c.onnx.shapes import (
    graph_label,
    runtime_shape_operand,
    static_shape,
    tensor_types,
)

CONTROL_FLOW_OPS = frozenset({"If", "Loop", "Scan"})

# Ops whose output shape is a function of input values, not of input shapes: only terminal
# results can carry a runtime length; kernels verify any fixed lengths at runtime.
DATA_DEPENDENT_SHAPE_OPS = frozenset(
    {"NonZero", "Unique", "Compress", "NonMaxSuppression"}
)


def verify_static(model: ModelProto, views: Container[str] = ()) -> None:
    """Raise a `CompileError` unless every tensor of the graph is statically compilable."""
    graph = model.graph
    types = tensor_types(graph)
    constants = {initializer.name for initializer in graph.initializer}
    for node in graph.node:
        _verify_node(graph, node, constants, types, views)
    if graph.sparse_initializer:
        names = ", ".join(
            f"`{sparse.values.name}`" for sparse in graph.sparse_initializer
        )
        raise CompileError(
            f"Graph `{graph_label(graph)}`: sparse initializers ({names}) are not "
            "supported by the C compiler."
        )

    for entry in graph.input:
        if entry.name in views:
            continue
        value = types.get(entry.name)
        if value is not None and value.HasField("map_type"):
            _verify_map_input(graph, entry.name, value)
            continue
        if value is not None and value.HasField("optional_type"):
            if any(out.name == entry.name for out in graph.output):
                raise CompileError(
                    f"Optional output `{entry.name}` requires a presence flag."
                )
            value = value.optional_type.elem_type
        _verify_tensor(graph, entry.name, value, f"input `{entry.name}`")
    for initializer in graph.initializer:
        _verify_tensor(
            graph,
            initializer.name,
            types.get(initializer.name),
            f"initializer `{initializer.name}`",
        )
    for node in graph.node:
        for index, name in enumerate(node.output):
            if not name or name in views:
                continue
            _verify_tensor(
                graph,
                name,
                types.get(name),
                f"output {index} of node `{_node_label(node)}`",
            )


def _verify_map_input(graph: GraphProto, name: str, value: TypeProto) -> None:
    mapping = value.map_type
    scalar = mapping.value_type
    if (
        mapping.key_type not in (TensorProto.INT64, TensorProto.STRING)
        or not scalar.HasField("tensor_type")
        or scalar.tensor_type.shape.dim
        or scalar.tensor_type.elem_type
        not in (
            TensorProto.INT64,
            TensorProto.STRING,
            TensorProto.FLOAT,
            TensorProto.DOUBLE,
        )
    ):
        raise CompileError(
            f"Map input `{name}` needs int64 or string keys and scalar values."
        )
    for node in graph.node:
        if name in outer_scope_names(node) or (
            name in node.input
            and (
                node.domain != ML_DOMAIN
                or node.op_type not in {"CastMap", "DictVectorizer"}
            )
        ):
            raise CompileError(
                f"Map input `{name}` cannot be used by `{node.op_type}`."
            )
    if any(entry.name == name for entry in graph.output):
        raise CompileError(f"Map input `{name}` cannot be a graph output.")


def _verify_node(
    graph: GraphProto,
    node: NodeProto,
    constants: Container[str],
    types: Mapping[str, TypeProto],
    views: Container[str],
) -> None:
    if not supports_storage(node, types):
        name = next(
            name
            for name in (*node.input, *node.output)
            if name in types
            and (
                types[name].tensor_type.elem_type in STORAGE_TYPES
                or types[name].tensor_type.elem_type == TensorProto.STRING
            )
        )
        dtype = element_type_name(types[name].tensor_type.elem_type)
        role = "initializer" if name in constants else "tensor"
        raise CompileError(
            f"Graph `{graph_label(graph)}`: node `{_node_label(node)}` cannot apply "
            f"`{node.op_type}` to {role} `{name}` of element type `{dtype}`; "
            "this operation is not implemented at that precision."
        )
    domain = normalize_domain(node.domain)
    if domain != "":
        return
    operand = runtime_shape_operand(node, constants, types)
    if operand is not None:
        raise CompileError(
            f"Graph `{graph_label(graph)}`: node `{_node_label(node)}` takes the shape of "
            f"its `{node.op_type}` output from `{operand}`, which no initializer or "
            "constant folding fixes; that shape then depends on input data, which the C "
            "compiler requires to be known at compile time."
        )
    if node.op_type == "If":
        predicate = types.get(node.input[0]) if len(node.input) == 1 else None
        shape = static_shape(predicate)
        branches = {a.name: a.g for a in node.attribute}
        if (
            predicate is None
            or predicate.tensor_type.elem_type != TensorProto.BOOL
            or shape is None
            or math.prod(shape) != 1
            or len(node.attribute) != 2
            or set(branches) != {"then_branch", "else_branch"}
            or any(
                branch.input or len(branch.output) != len(node.output)
                for branch in branches.values()
            )
            or not node.output
            or any(
                name not in views and static_shape(types.get(name)) is None
                for name in node.output
            )
        ):
            raise CompileError(
                f"Graph `{graph_label(graph)}`: node `{_node_label(node)}` uses control flow "
                "op `If`, which requires a single boolean and branches "
                "with matching fixed tensor outputs."
            )
        return
    if node.op_type == "Scan":
        bodies = [a.g for a in node.attribute if a.name == "body"]
        inputs = node.input[1:] if node.input and not node.input[0] else node.input
        if (
            not inputs
            or not node.output
            or len(bodies) != 1
            or len(bodies[0].input) != len(inputs)
            or len(bodies[0].output) != len(node.output)
            or any(
                static_shape(types.get(name)) is None
                for name in (*inputs, *node.output)
            )
        ):
            raise CompileError(
                f"Graph `{graph_label(graph)}`: node `{_node_label(node)}` uses control flow "
                "op `Scan`, which requires a body with fixed tensor layouts "
                "and no variable sequence lengths."
            )
        return
    if node.op_type == "Loop":
        if (
            len(node.input) < 2
            or not all(node.input[2:])
            or not all(node.output)
            or not node.output
            or len(node.output) < len(node.input) - 2
            or len(node.attribute) != 1
            or node.attribute[0].name != "body"
            or len(node.attribute[0].g.input) != len(node.input)
            or len(node.attribute[0].g.output) != len(node.output) + 1
            or any(
                name not in views and static_shape(types.get(name)) is None
                for name in node.output
            )
        ):
            raise CompileError(
                f"Graph `{graph_label(graph)}`: node `{_node_label(node)}` uses control flow "
                "op `Loop`, which requires fixed state shapes "
                "and statically sized scan outputs."
            )
        return
    if node.op_type in DATA_DEPENDENT_SHAPE_OPS and any(
        static_shape(types.get(name)) is None for name in node.output if name
    ):
        raise CompileError(
            f"Graph `{graph_label(graph)}`: node `{_node_label(node)}` uses op "
            f"`{node.op_type}` (domain `{display_domain(domain)}`), whose output shape "
            "depends on input data; variable-length results must be terminal graph outputs."
        )


def _verify_tensor(
    graph: GraphProto, name: str, type_proto: TypeProto | None, role: str
) -> None:
    label = f"Graph `{graph_label(graph)}`: {role}"
    if type_proto is None or not type_proto.WhichOneof("value"):
        raise CompileError(
            f"{label} has no type; the C compiler could not infer one for tensor `{name}`."
        )
    kind = type_proto.WhichOneof("value")
    if kind != "tensor_type":
        raise CompileError(
            f"{label} has type `{kind}`, which the C compiler does not support; only "
            "tensors can be compiled."
        )
    elem_type = type_proto.tensor_type.elem_type
    if not is_supported(elem_type):
        raise CompileError(
            f"{label} has element type `{element_type_name(elem_type)}`, which the C "
            "compiler does not support."
        )
    if static_shape(type_proto) is None:
        raise CompileError(
            f"{label} has shape `{_shape_label(type_proto)}`, which is not static; bind "
            "its symbolic dimensions with `dim_bindings` or remove the data-dependent "
            "computation that produces it."
        )


def _shape_label(type_proto: TypeProto) -> str:
    tensor_type = type_proto.tensor_type
    if not tensor_type.HasField("shape"):
        return "<unknown rank>"
    dims = []
    for dim in tensor_type.shape.dim:
        kind = dim.WhichOneof("value")
        dims.append(str(dim.dim_value) if kind == "dim_value" else dim.dim_param or "?")
    return f"[{', '.join(dims)}]"


def _node_label(node: NodeProto) -> str:
    return node.name or f"<unnamed {node.op_type}>"
