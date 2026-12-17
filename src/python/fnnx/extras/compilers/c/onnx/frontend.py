"""The compiler frontend: from a loaded model to a fully static, verified graph."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from onnx import ModelProto, TensorProto, helper

from fnnx.extras.compilers.c.onnx import folding, shapes
from fnnx.extras.compilers.c.onnx.bounds import (
    SequenceLayout,
    bound_outputs,
    pack_sequences,
)
from fnnx.extras.compilers.c.onnx.branches import inline_constant_branches
from fnnx.extras.compilers.c.onnx.constraints import (
    ExtentChecks,
    constrain_inputs,
    scalarize_ranges,
)
from fnnx.extras.compilers.c.onnx.extents import constrain_extents
from fnnx.extras.compilers.c.onnx.layout import infer_layouts
from fnnx.extras.compilers.c.onnx.loader import LoadedModel, normalize_domain
from fnnx.extras.compilers.c.onnx.ops.dictionary import infer_map_outputs
from fnnx.extras.compilers.c.onnx.sequence_loops import (
    SequenceLoop,
    mapped_inputs,
    plan_sequence_loops,
)
from fnnx.extras.compilers.c.onnx.sequence_views import SequenceViewSpec, borrowed_views
from fnnx.extras.compilers.c.onnx.sequences import lower_sequences
from fnnx.extras.compilers.c.onnx.verify import verify_static
from fnnx.extras.compilers.c.onnx.zipmap import ClassLabels, remove_zipmap


@dataclass(frozen=True)
class PreparedModel:
    """A graph whose every tensor has a static shape and a supported element type."""

    model: ModelProto
    opsets: dict[str, int]
    dim_bindings: dict[str, int]
    class_labels: tuple[ClassLabels, ...] = ()
    input_checks: ExtentChecks = field(default_factory=dict)
    output_axes: dict[str, int] = field(default_factory=dict)
    sequence_loops: dict[str, SequenceLoop] = field(default_factory=dict)
    views: dict[str, SequenceViewSpec] = field(default_factory=dict)
    sequences: dict[str, SequenceLayout] = field(default_factory=dict)
    split_totals: dict[str, int] = field(default_factory=dict)
    scalar_weights: dict[str, TensorProto] = field(default_factory=dict)


def prepare_model(
    loaded: LoadedModel, *, dim_bindings: Mapping[str, int] | None = None
) -> PreparedModel:
    """Bind symbolic dimensions, fold constants to fixpoint, and verify the result."""
    model = ModelProto()
    model.CopyFrom(loaded.model)
    bindings = dim_bindings or {}

    shapes.drop_shadowed_inputs(model)
    # Before the declared types are snapshotted: the entry a removed `ZipMap` leaves behind
    # describes a sequence of maps, which is nothing the tensor taking its place could fall
    # back on.
    class_labels = remove_zipmap(model)
    declared_outputs = shapes.declared_output_types(model.graph)
    applied = shapes.bind_dims(model, bindings, mapped=mapped_inputs(model.graph))
    if any(entry.type.HasField("map_type") for entry in model.graph.input):
        applied.update(infer_map_outputs(model.graph, bindings, loaded.model.graph))
    folding.prune_unused_dropout_masks(model.graph)
    shapes.drop_empty_shape_operands(model)
    shapes.state_inference_defaults(model)
    split_totals: dict[str, int] = {}
    lower_sequences(model.graph, loaded.opsets, split_totals)
    model = shapes.infer_shapes(model)
    input_checks = constrain_inputs(model.graph)
    while (
        scalarize_ranges(model.graph)
        or folding.fold_constants(model, loaded.opsets)
        or inline_constant_branches(model.graph)
        or lower_sequences(model.graph, loaded.opsets, split_totals)
        or _infer_scan_captures(model)
        or infer_layouts(model.graph)
        or constrain_extents(model.graph, input_checks)
    ):
        model = shapes.infer_shapes(model)
    applied.update(
        shapes.apply_declared_output_shapes(model, declared_outputs, bindings)
    )
    folding.prune_unused_initializers(model.graph)
    folding.prune_stale_value_info(model.graph)

    output_axes = bound_outputs(model.graph)
    sequences = pack_sequences(model.graph)
    views = borrowed_views(model.graph, loaded.opsets.get("", 0))
    sequence_loops = plan_sequence_loops(
        model.graph, loaded.opsets.get("", 0), views, loaded.model.graph
    )
    verify_static(model, views)
    return PreparedModel(
        model=model,
        opsets=dict(loaded.opsets),
        dim_bindings=applied,
        class_labels=class_labels,
        input_checks=input_checks,
        output_axes=output_axes,
        sequences=sequences,
        views=views,
        sequence_loops=sequence_loops,
        split_totals=split_totals,
        scalar_weights=folding.uniform_weights(
            model.graph, loaded.opsets, include_initializers=True
        ),
    )


def _infer_scan_captures(model: ModelProto) -> bool:
    # ONNX passes the types of lexical captures into Scan, but can lose their
    # values. Infer one body with its actual initializers, never one per step.
    graph = model.graph
    bodies = [
        attr.g
        for node in graph.node
        if node.op_type == "Scan" and not normalize_domain(node.domain)
        for attr in node.attribute
        if attr.name == "body"
        and any(shapes.static_shape(out.type) is None for out in attr.g.output)
    ]
    if not bodies:
        return False
    constants = {t.name: t for t in graph.initializer}
    types = shapes.tensor_types(graph)
    changed = False
    for body in bodies:
        captures = folding.free_names(body)
        if not captures.intersection(constants) or not captures <= types.keys():
            continue
        scoped = helper.make_model(body, opset_imports=model.opset_import)
        del scoped.graph.value_info[:]
        for name in sorted(captures):
            if name in constants:
                scoped.graph.initializer.append(constants[name])
            else:
                scoped.graph.input.append(helper.make_value_info(name, types[name]))
        inferred = shapes.infer_shapes(scoped)
        for original, resolved in zip(body.output, inferred.graph.output, strict=True):
            shape = shapes.static_shape(resolved.type)
            if shape is not None:
                changed |= shapes._resolve_alias(
                    original, resolved.type.tensor_type.elem_type, shape, "Scan body"
                )
    return changed
