"""Model loading, external-data resolution, and per-domain opset resolution."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import onnx
import onnx.defs
from onnx import AttributeProto, ModelProto, NodeProto

# onnx exposes no public walker over every tensor of a model (initializers plus the
# ones nested in subgraph attributes), which is what external-data detection needs.
from onnx.external_data_helper import (
    _get_all_tensors,
    load_external_data_for_model,
    uses_external_data,
)

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import STORAGE_TYPES, element_bits
from fnnx.extras.compilers.c.onnx.equation import split_equation, split_term

STANDARD_DOMAIN = ""
ML_DOMAIN = "ai.onnx.ml"
OPTIMIZER_DOMAIN = "ai.onnx.preview.training"
_OPTIMIZER_INPUT_GROUPS = {"Adagrad": 3, "Adam": 4, "Momentum": 3}
SUPPORTED_DOMAINS = (STANDARD_DOMAIN, ML_DOMAIN)

_DOMAIN_ALIASES = {"ai.onnx": STANDARD_DOMAIN}


def normalize_domain(domain: str) -> str:
    return _DOMAIN_ALIASES.get(domain, domain)


def display_domain(domain: str) -> str:
    normalized = normalize_domain(domain)
    return "ai.onnx" if normalized == STANDARD_DOMAIN else normalized


@lru_cache(maxsize=None)
def max_supported_opset(domain: str) -> int:
    """Highest opset version the installed `onnx` package defines for `domain`."""
    normalized = normalize_domain(domain)
    if normalized == STANDARD_DOMAIN:
        return onnx.defs.onnx_opset_version()
    versions = [
        schema.since_version
        for schema in onnx.defs.get_all_schemas_with_history()
        if schema.domain == normalized
    ]
    if not versions:
        raise ValueError(
            f"The installed `onnx` package defines no schemas for domain `{normalized}`."
        )
    return max(versions)


@dataclass(frozen=True)
class LoadedModel:
    model: ModelProto
    opsets: dict[str, int]

    def opset_for(self, domain: str) -> int:
        normalized = normalize_domain(domain)
        version = self.opsets.get(normalized)
        if version is None:
            raise CompileError(
                f"Model imports no opset for domain `{display_domain(normalized)}`."
            )
        return version


def load_model(
    source: str | os.PathLike[str] | ModelProto,
    *,
    base_dir: str | os.PathLike[str] | None = None,
) -> LoadedModel:
    """Load an ONNX model, embed its external data, and resolve its opset imports.

    `base_dir` is where external tensor files are looked up; it defaults to the directory
    holding `source` when a path is given, and is required for an in-memory proto whose
    tensors live in external files. The caller's proto is never mutated.
    """
    if isinstance(source, ModelProto):
        model = ModelProto()
        model.CopyFrom(source)
        data_dir = Path(base_dir) if base_dir is not None else None
    else:
        path = Path(source)
        if not path.is_file():
            raise CompileError(f"ONNX model file not found: `{path}`.")
        try:
            model = onnx.load_model(os.fspath(path), load_external_data=False)
        except Exception as exc:
            raise CompileError(f"Failed to parse ONNX model `{path}`: {exc}") from exc
        data_dir = Path(base_dir) if base_dir is not None else path.parent

    if model.ir_version > onnx.IR_VERSION:
        raise CompileError(
            f"Model IR version {model.ir_version} is newer than the installed `onnx` package "
            f"({onnx.__version__}) supports (at most {onnx.IR_VERSION}); "
            "upgrade `onnx` to compile this model."
        )
    if model.ir_version in (1, 2):
        from fnnx.extras.compilers.c.onnx.legacy_pool_shapes import normalize_pool_pads

        normalize_pool_pads(model)
    # IR 1 and 2 predate required imports. ONNX assigns these models opset 1.
    if model.ir_version in (1, 2) and not model.opset_import:
        model.opset_import.add(domain=STANDARD_DOMAIN, version=1)
        model.ir_version = 3
    _embed_external_data(model, data_dir)
    _validate_packed_tensors(model)
    _validate_inference_inputs(model)
    model = _inline_preview_attention(model)
    if any(i.domain == OPTIMIZER_DOMAIN for i in model.opset_import):
        from fnnx.extras.compilers.c.onnx.gradients import lower_gradients

        model = lower_gradients(model)
    _remove_unused_foreign_imports(model)
    opsets = resolve_opsets(model)
    if 0 < opsets.get(STANDARD_DOMAIN, 0) < 6:
        _validate_initial_schemas(model, opsets)
    return LoadedModel(model=model, opsets=opsets)


def _validate_initial_schemas(model: ModelProto, opsets: dict[str, int]) -> None:
    # Many initial revisions lack ONNX shape functions, so normal inference
    # will not catch e.g. attributes introduced by later revisions.
    opset = opsets[STANDARD_DOMAIN]
    ctx = onnx.checker.C.CheckerContext()
    ctx.ir_version = model.ir_version
    ctx.opset_imports = {**opsets, "ai.onnx": opset}
    nested = any(
        attr.HasField("g") or attr.graphs
        for node in model.graph.node
        for attr in node.attribute
    )
    if nested:
        # Checking each If/Loop alone loses its lexical scope. Checking the
        # enclosing graph as a body preserves captures and still allows this
        # compiler to infer missing graph-output types.
        body = onnx.helper.make_attribute("body", model.graph)
        try:
            onnx.checker.check_attribute(body, ctx)
        except onnx.checker.ValidationError as exc:
            raise CompileError(f"Invalid graph at opset {opset}: {exc}") from exc
    pending = list(reversed(model.graph.node))
    while pending:
        node = pending.pop()
        pending.extend(_attribute_nodes(node.attribute))
        if normalize_domain(node.domain) != STANDARD_DOMAIN:
            continue
        try:
            schema = onnx.defs.get_schema(node.op_type, opset)
        except onnx.defs.SchemaError:
            continue  # Retain dispatch's nearest-revision diagnostic.
        try:
            if not nested:
                onnx.checker.check_node(node, ctx)
        except onnx.checker.ValidationError as exc:
            raise CompileError(
                f"Invalid `{node.op_type}` at opset {opset}: {exc}"
            ) from exc
        # These flags permit input reuse. Only the workspace planner decides aliasing.
        for attr in node.attribute:
            if attr.name == "consumed_inputs":
                if (
                    attr.name not in schema.attributes
                    or len(attr.ints) != len(node.input)
                    or any(bit not in (0, 1) for bit in attr.ints)
                ):
                    raise CompileError(
                        f"Invalid `consumed_inputs` for `{node.op_type}`."
                    )
                if not schema.attributes[attr.name].required:
                    node.attribute.remove(attr)
                break


def _inline_preview_attention(model: ModelProto) -> ModelProto:
    """Convert schema-defined FlexAttention to ordinary ONNX nodes before dispatch."""
    domain = "ai.onnx.preview"
    function = (domain, "FlexAttention")
    if not any((n.domain, n.op_type) == function for n in model.graph.node):
        return model
    versions = {i.version for i in model.opset_import if i.domain == domain}
    if versions != {1} or model.functions or model.training_info:
        raise CompileError(
            "FlexAttention requires preview opset 1 and a graph without local "
            "functions or training bodies."
        )
    try:
        # The schema and the inliner option both postdate the minimum ONNX
        # version. Require a fully checked expansion under the caller's opsets.
        from onnx import inliner

        onnx.defs.get_schema(function[1], 1, domain)
        onnx.checker.check_model(model, full_check=True, check_custom_domain=True)
        expanded = inliner.inline_selected_functions(
            model, [function], inline_schema_functions=True
        )
        onnx.checker.check_model(expanded, full_check=True, check_custom_domain=True)
    except Exception as error:
        raise CompileError(
            f"Installed ONNX could not expand and validate FlexAttention: {error}"
        ) from error
    return expanded


def _attribute_nodes(attributes: Iterable[AttributeProto]) -> Iterable[NodeProto]:
    for attribute in attributes:
        if attribute.HasField("g"):
            yield from attribute.g.node
        for graph in attribute.graphs:
            yield from graph.node


def _model_domains(model: ModelProto) -> tuple[str, ...]:
    """Admit only explicit, caller-owned optimizer steps in the preview domain."""
    steps = [node for node in model.graph.node if node.domain == OPTIMIZER_DOMAIN]
    if not steps:
        return SUPPORTED_DOMAINS
    versions = {i.version for i in model.opset_import if i.domain == OPTIMIZER_DOMAIN}
    if versions != {1} or model.functions or model.training_info:
        raise CompileError(
            "Optimizer steps require preview training opset 1 and a graph without "
            "local functions or training bodies."
        )
    for node in steps:
        width = _OPTIMIZER_INPUT_GROUPS.get(node.op_type)
        if width is None or node.overload:
            raise CompileError(f"Unsupported `{OPTIMIZER_DOMAIN}` op `{node.op_type}`.")
        count, remainder = divmod(len(node.input) - 2, width)
        if (
            count < 1
            or remainder
            or len(node.output) != (width - 1) * count
            or not all(node.input)
            or not all(node.output)
        ):
            raise CompileError(
                f"Node `{node.name}`: incomplete {node.op_type} parameter groups."
            )
    pending = list(model.graph.node)
    while pending:
        for child in _attribute_nodes(pending.pop().attribute):
            if child.domain == OPTIMIZER_DOMAIN:
                raise CompileError("Nested optimizer steps are not supported.")
            pending.append(child)
    return (*SUPPORTED_DOMAINS, OPTIMIZER_DOMAIN)


def _model_nodes(model: ModelProto) -> Iterable[NodeProto]:
    pending = list(model.graph.node)
    for function in model.functions:
        pending.extend(function.node)
        pending.extend(_attribute_nodes(function.attribute_proto))
    for training in model.training_info:
        pending.extend(training.initialization.node)
        pending.extend(training.algorithm.node)
    while pending:
        node = pending.pop()
        yield node
        pending.extend(_attribute_nodes(node.attribute))


def _validate_inference_inputs(model: ModelProto) -> None:
    for node in _model_nodes(model):
        if normalize_domain(node.domain) != STANDARD_DOMAIN:
            continue
        # ONNX 1.16 can divide by zero in native convolution shape inference.
        if node.op_type in {
            "Conv",
            "ConvInteger",
            "QLinearConv",
            "ConvTranspose",
            "DeformConv",
        }:
            for attr in node.attribute:
                if attr.name == "strides" and any(step <= 0 for step in attr.ints):
                    raise CompileError(
                        f"Node `{node.name or node.op_type}`: invalid `strides`; "
                        "ONNX defines them as positive."
                    )
        # ONNX 1.23 can fail to advance past malformed Einsum tokens.
        if node.op_type != "Einsum":
            continue
        label = node.name or "<unnamed Einsum>"
        for attr in node.attribute:
            if attr.name != "equation" or attr.ref_attr_name:
                continue
            text, inputs, _ = split_equation(label, attr.s)
            for term in inputs:
                split_term(label, term)
            attr.s = text.encode("ascii")


def _remove_unused_foreign_imports(model: ModelProto) -> None:
    domains = {normalize_domain(n.domain) for n in _model_nodes(model)}
    domains.update(normalize_domain(f.domain) for f in model.functions)
    allowed = _model_domains(model)
    unsupported = domains.difference(allowed)
    if unsupported:
        raise CompileError(f"Model uses unsupported opset domain `{min(unsupported)}`.")
    unused: dict[str, int] = {}
    for entry in model.opset_import:
        domain = normalize_domain(entry.domain)
        if domain in allowed:
            continue
        if (
            entry.version < 1
            or unused.setdefault(domain, entry.version) != entry.version
        ):
            raise CompileError(f"Invalid or conflicting opset imports for `{domain}`.")
    if unused:
        keep = [
            i for i in model.opset_import if normalize_domain(i.domain) not in unused
        ]
        del model.opset_import[:]
        model.opset_import.extend(keep)


def resolve_opsets(model: ModelProto) -> dict[str, int]:
    """Map every imported domain, normalized, to the opset version the model requests."""
    opsets: dict[str, int] = {}
    allowed = _model_domains(model)
    for imported in model.opset_import:
        domain = normalize_domain(imported.domain)
        if domain not in allowed:
            supported = " and ".join(display_domain(d) for d in SUPPORTED_DOMAINS)
            raise CompileError(
                f"Model imports unsupported opset domain `{imported.domain}`; "
                f"the C compiler supports only {supported}."
            )
        if imported.version < 1:
            raise CompileError(
                f"Model imports invalid opset version {imported.version} "
                f"for domain `{display_domain(domain)}`."
            )
        maximum = max_supported_opset(domain)
        if imported.version > maximum:
            raise CompileError(
                f"Model imports opset version {imported.version} for domain "
                f"`{display_domain(domain)}`, but the installed `onnx` package "
                f"({onnx.__version__}) defines at most version {maximum} for that domain; "
                "upgrade `onnx` to compile this model."
            )
        previous = opsets.get(domain)
        if previous is not None and previous != imported.version:
            raise CompileError(
                f"Model imports conflicting opset versions {previous} and {imported.version} "
                f"for domain `{display_domain(domain)}`."
            )
        opsets[domain] = imported.version
    if not opsets:
        raise CompileError("Model imports no opsets.")
    return opsets


def _embed_external_data(model: ModelProto, data_dir: Path | None) -> None:
    external = [
        tensor for tensor in _get_all_tensors(model) if uses_external_data(tensor)
    ]
    if not external:
        return
    if data_dir is None:
        names = ", ".join(f"`{tensor.name}`" for tensor in external[:3])
        raise CompileError(
            f"Model stores tensors ({names}) in external files, but no directory to resolve "
            "them against is known; pass `base_dir` when compiling an in-memory model."
        )
    try:
        load_external_data_for_model(model, os.fspath(data_dir))
    except Exception as exc:
        raise CompileError(
            f"Failed to load external tensor data from `{data_dir}`: {exc}"
        ) from exc


def _validate_packed_tensors(model: ModelProto) -> None:
    for tensor in _get_all_tensors(model):
        if tensor.data_type not in STORAGE_TYPES:
            continue
        width = element_bits(tensor.data_type)
        if width >= 8:
            continue
        elements = math.prod(tensor.dims)
        packed_bytes = (elements * width + 7) // 8
        if tensor.HasField("raw_data"):
            valid = len(tensor.raw_data) >= packed_bytes
        elif width == 6:
            # ONNX stores one FP6 value per int32, but INT2/4 use packed bytes.
            valid = len(tensor.int32_data) == elements
        else:
            valid = len(tensor.int32_data) >= packed_bytes
        if not valid or any(dim < 0 for dim in tensor.dims):
            raise CompileError(
                f"Packed tensor `{tensor.name}` has invalid storage for its shape."
            )
