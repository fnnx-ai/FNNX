"""One checked runtime length for external Scan sequences with fixed-size frames."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from onnx import AttributeProto, GraphProto

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.codegen import IOTensor, Program, build_program
from fnnx.extras.compilers.c.onnx.folding import outer_scope_names
from fnnx.extras.compilers.c.onnx.frontend import prepare_model
from fnnx.extras.compilers.c.onnx.loader import LoadedModel, normalize_domain
from fnnx.extras.compilers.c.onnx.runtime_dims import RuntimeDim, ShapeTerm
from fnnx.extras.compilers.c.onnx.shapes import static_shape


def _fixed_body(graph: GraphProto) -> bool:
    if any(
        static_shape(v.type) is None
        for v in (*graph.input, *graph.output, *graph.value_info)
    ):
        return False
    return all(
        attr.type != AttributeProto.GRAPHS
        and (attr.type != AttributeProto.GRAPH or _fixed_body(attr.g))
        for node in graph.node
        for attr in node.attribute
    )


def _isolated(graph: GraphProto, axes: Mapping[str, int]) -> bool:
    """Only Scan can see a sequence, and only through a sliced parameter."""
    if not graph.node:
        return False
    scan = graph.node[-1]
    if scan.op_type != "Scan" or normalize_domain(scan.domain):
        return False
    if len(set(scan.input)) != len(scan.input):
        return False
    attrs = {a.name: a for a in scan.attribute}
    if "num_scan_inputs" not in attrs or "body" not in attrs:
        return False
    states = len(scan.input) - attrs["num_scan_inputs"].i
    if not 0 <= states < len(scan.input) or states > len(scan.output):
        return False
    if set(scan.output) != {v.name for v in graph.output}:
        return False
    variable = set(axes)
    if variable != set((*scan.input[states:], *scan.output[states:])):
        return False
    if variable.intersection((*scan.input[:states], *scan.output[:states])):
        return False
    if variable.intersection(t.name for t in graph.initializer):
        return False
    if variable.intersection(outer_scope_names(scan)) or not _fixed_body(
        attrs["body"].g
    ):
        return False
    for node in graph.node[:-1]:
        if node.op_type == "Scan" or variable.intersection((*node.input, *node.output)):
            return False
        if any(
            a.type in (AttributeProto.GRAPH, AttributeProto.GRAPHS)
            for a in node.attribute
        ):
            return False

    for kind, names, ports in (
        ("input", scan.input[states:], graph.input),
        ("output", scan.output[states:], graph.output),
    ):
        ranks = {port.name: len(port.type.tensor_type.shape.dim) for port in ports}
        attr = attrs.get(f"scan_{kind}_axes")
        declared = tuple(attr.ints) if attr is not None else (0,) * len(names)
        if len(declared) != len(names):
            return False
        for name, axis in zip(names, declared, strict=True):
            rank = ranks.get(name, 0)
            if not -rank <= axis < rank or axis % rank != axes[name]:
                return False
    return True


def direct_scan(
    loaded: LoadedModel,
    dims: tuple[RuntimeDim, ...],
    *,
    prefix: str | None,
    dim_bindings: Mapping[str, int],
) -> Program | None:
    """Removing the declared scan axes leaves the same graph for every legal length."""
    if len(dims) != 1 or dims[0].maximum == 1 or loaded.opsets.get("", 0) < 9:
        return None
    dim = dims[0]
    graph = loaded.model.graph
    if not graph.node or graph.node[-1].op_type != "Scan":
        return None
    if any(static_shape(v.type) is None for v in graph.value_info):
        return None
    axes: dict[str, int] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    for port in (*graph.input, *graph.output):
        tensor = port.type.tensor_type
        if not tensor.HasField("shape") or port.name in shapes:
            return None
        shape: list[int] = []
        for i, size in enumerate(tensor.shape.dim):
            if size.dim_param == dim.name and port.name not in axes:
                axes[port.name] = i
                shape.append(dim.maximum)
            elif size.HasField("dim_value"):
                shape.append(size.dim_value)
            else:
                return None
        shapes[port.name] = tuple(shape)
    if not axes or not _isolated(graph, axes):
        return None
    try:
        prepared = prepare_model(
            loaded, dim_bindings={**dim_bindings, dim.name: dim.maximum}
        )
        if not _isolated(prepared.model.graph, axes):
            return None
        program = build_program(
            prepared, prefix=prefix, runtime_dims=dims, scan_time=dim
        )
    except CompileError:
        return None
    ports = (*program.inputs, *program.outputs)
    if {t.name: t.shape for t in ports} != shapes:
        return None

    def shaped(tensor: IOTensor) -> IOTensor:
        axis = axes.get(tensor.name)
        terms = tuple(
            ShapeTerm(size, dim.name, 1) if i == axis else ShapeTerm(size)
            for i, size in enumerate(tensor.shape)
        )
        return replace(tensor, runtime_shape=terms)

    return replace(
        program,
        inputs=tuple(map(shaped, program.inputs)),
        outputs=tuple(map(shaped, program.outputs)),
        dim_bindings={k: v for k, v in program.dim_bindings.items() if k != dim.name},
    )
