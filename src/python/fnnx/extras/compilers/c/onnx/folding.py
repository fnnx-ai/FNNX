"""Compile-time constant folding through the official ONNX reference evaluator."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from functools import lru_cache

import numpy as np
import onnx.defs
from onnx import (
    AttributeProto,
    GraphProto,
    ModelProto,
    NodeProto,
    TensorProto,
    TypeProto,
    helper,
)
from onnx.numpy_helper import from_array, to_array
from onnx.reference import ReferenceEvaluator

# The evaluator's versioned implementation classes are the mechanical record of where it
# distinguishes an op's historical semantics; onnx exposes them only through this builder.
from onnx.reference.ops._op_list import (
    _build_registered_operators as _standard_implementations,
)
from onnx.reference.ops.aionnxml._op_list import (
    _build_registered_operators as _ml_implementations,
)

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import (
    BINARY_FORMATS,
    C_TYPES,
    E8M0,
    FLOAT_TYPES,
    SUBBYTE_INTS,
)
from fnnx.extras.compilers.c.onnx.loader import (
    ML_DOMAIN,
    OPTIMIZER_DOMAIN,
    STANDARD_DOMAIN,
    normalize_domain,
)
from fnnx.extras.compilers.c.onnx.shapes import static_shape, tensor_types

# Ops whose output is a function of its input's shape alone, so a statically-shaped input
# makes them constant even though its values are not known until run time.
_SHAPE_ONLY_OPS = frozenset({"Shape", "Size"})

# Ops that draw from a random distribution: their output is not a function of their inputs,
# so folding one would bake a single draw into the artifact — silently turning an
# unsupported op into a wrong-but-compiling constant, and making the output non-deterministic
# across compiles. `Dropout` is listed because it samples a mask in training mode; the
# inference-mode identity it also serves is compiled as a kernel instead.
NONDETERMINISTIC_OPS = frozenset(
    {
        "Bernoulli",
        "Dropout",
        "Multinomial",
        "RandomNormal",
        "RandomNormalLike",
        "RandomUniform",
        "RandomUniformLike",
    }
)


def evaluator_is_version_faithful(
    domain: str, op_type: str, opset_version: int
) -> bool:
    """Whether `onnx.reference` implements the op exactly as `opset_version` defines it.

    The evaluator carries a versioned implementation class per revision whose semantics it
    distinguishes, and applies the newest one to every later opset; an op it has no class
    for at all it runs by expanding the ONNX function body of the schema the imported opset
    selects, which is the newest revision's body from that revision on. Either way it is
    faithful when the requested opset selects a schema revision a versioned class
    implements, or one at or after the newest revision the evaluator distinguishes — the
    schema history's own newest, where there are no versioned classes to go by. Anything
    older gets the wrong semantics silently, and is refused here rather than folded.
    """
    normalized = normalize_domain(domain)
    revision = _schema_revision(normalized, op_type, opset_version)
    if revision is None:
        return False
    # Gemm-6 ignores beta for a matrix bias when broadcast=0. BatchNorm-6
    # returns a nested tuple in training, and -9 uses training statistics
    # even for inference whenever momentum has its default value.
    if normalized == STANDARD_DOMAIN and (
        (op_type == "Gemm" and revision == 6)
        or (op_type == "BatchNormalization" and revision in (6, 9))
    ):
        return False
    # ONNX 1.22's AveragePool_1 counts padding in the divisor. Revision 1
    # requires excluding it, so even constant inputs must reach the C kernel.
    if normalized == STANDARD_DOMAIN and op_type == "AveragePool" and revision == 1:
        return False
    implemented = _implemented_revisions(normalized, op_type)
    if implemented and revision in implemented:
        return True
    # ConstantOfShape-9 through -25 differ only in which fill element types
    # they admit. Each applies the same one-element broadcast and float32 default.
    if (
        normalized == STANDARD_DOMAIN
        and op_type == "ConstantOfShape"
        and revision in (9, 20, 21, 23, 24, 25)
        and _latest_revision(normalized, op_type) in (9, 20, 21, 23, 24, 25)
    ):
        return True
    newest = max(implemented) if implemented else _latest_revision(normalized, op_type)
    return newest is not None and revision >= newest


# Only these operands are addressed by kernels that accept zero strides.
_SCALAR_WEIGHTS = {
    "Conv": (1, 2),
    "ConvTranspose": (1, 2),
    "Gemm": (0, 1, 2),
    "BatchNormalization": (1, 2, 3, 4),
    "Add": (0, 1),
    "Sub": (0, 1),
    "Mul": (0, 1),
    "Div": (0, 1),
}


def _scalar_operands(graph: GraphProto, version: int) -> set[str]:
    # Kernel registration imports this module while loading the operator set.
    from fnnx.extras.compilers.c.onnx.kernels import KERNELS

    runtime = {entry.name for entry in graph.input}
    allowed: set[str] = set()
    blocked = {entry.name for entry in graph.output}
    for node in graph.node:
        captures = outer_scope_names(node)
        blocked.update(captures)
        standard = normalize_domain(node.domain) == STANDARD_DOMAIN
        dynamic = not runtime.isdisjoint(node.input) or not runtime.isdisjoint(captures)
        if dynamic and not (standard and node.op_type in _SHAPE_ONLY_OPS):
            runtime.update(name for name in node.output if name)
        # Keep fully constant expressions available to the ordinary folder.
        positions = (
            _SCALAR_WEIGHTS.get(node.op_type, ()) if dynamic and standard else ()
        )
        if positions and KERNELS.select(STANDARD_DOMAIN, node.op_type, version) is None:
            positions = ()
        if node.op_type == "BatchNormalization" and (
            any(node.output[1:])
            or any(attr.name == "training_mode" and attr.i for attr in node.attribute)
        ):
            positions = ()
        for index, name in enumerate(node.input):
            if name:
                (allowed if index in positions else blocked).add(name)
    return allowed - blocked


def _scalar_fill(
    node: NodeProto, dims: TensorProto | None, output: TypeProto | None
) -> TensorProto | None:
    if (
        output is None
        or dims is None
        or dims.data_type != TensorProto.INT64
        or len(dims.dims) != 1
    ):
        return None
    shape = tuple(int(d) for d in to_array(dims))
    if (
        min(shape, default=0) < 1
        or math.prod(shape) <= 1
        or shape != static_shape(output)
    ):
        return None
    name = node.output[0]
    if not node.attribute:
        fill = helper.make_tensor(name, TensorProto.FLOAT, [1], [0.0])
    elif (
        len(node.attribute) == 1
        and node.attribute[0].name == "value"
        and node.attribute[0].type == AttributeProto.TENSOR
    ):
        fill = node.attribute[0].t
    else:
        return None
    if (
        list(fill.dims) == [1]
        and fill.data_type in (TensorProto.FLOAT, TensorProto.DOUBLE)
        and fill.data_type == output.tensor_type.elem_type
    ):
        return from_array(to_array(fill), name)
    return None


def uniform_initializer(value: TensorProto) -> TensorProto | None:
    if (
        value.data_type not in (TensorProto.FLOAT, TensorProto.DOUBLE)
        or math.prod(value.dims) <= 1
    ):
        return None
    data = to_array(value).reshape(-1)
    # Signed zeros must remain distinct.
    bits = data.view(np.uint32 if data.itemsize == 4 else np.uint64)
    return from_array(data[:1], value.name) if bits.min() == bits.max() else None


def uniform_weights(
    graph: GraphProto, opsets: Mapping[str, int], *, include_initializers: bool
) -> dict[str, TensorProto]:
    """Scalar storage for repeated coefficients, keeping ONNX's full logical shape."""
    version = opsets.get(STANDARD_DOMAIN, 0)
    allowed = _scalar_operands(graph, version)
    if not allowed:
        return {}
    weights: dict[str, TensorProto] = {}
    constants = {t.name: t for t in graph.initializer}
    if include_initializers:
        for name in sorted(allowed.intersection(constants)):
            scalar = uniform_initializer(constants[name])
            if scalar is not None:
                weights[name] = scalar
    if _schema_revision(STANDARD_DOMAIN, "ConstantOfShape", version) not in (
        9,
        20,
        21,
        23,
        24,
        25,
    ):
        return weights
    types = tensor_types(graph)
    for node in graph.node:
        if (
            node.op_type != "ConstantOfShape"
            or normalize_domain(node.domain) != STANDARD_DOMAIN
            or len(node.input) != 1
            or len(node.output) != 1
            or node.output[0] not in allowed
        ):
            continue
        name = node.output[0]
        scalar = _scalar_fill(node, constants.get(node.input[0]), types.get(name))
        if scalar is not None:
            weights[name] = scalar
    return weights


def fold_constants(model: ModelProto, opsets: Mapping[str, int]) -> int:
    """Replace every node with compile-time-constant inputs by its computed value.

    Returns the number of nodes folded. Nodes the evaluator cannot vouch for or cannot
    execute are left in place for kernel compilation: folding is what makes shape
    computations static, never a correctness requirement.
    """
    graph = model.graph
    constants = {initializer.name: initializer for initializer in graph.initializer}
    types = tensor_types(graph)
    kept: list[NodeProto] = []
    folded: list[TensorProto] = []
    uniform = (
        uniform_weights(graph, opsets, include_initializers=False)
        if any(node.op_type == "ConstantOfShape" for node in graph.node)
        else {}
    )

    for node in graph.node:
        if (
            node.op_type == "ConstantOfShape"
            and node.output
            and node.output[0] in uniform
        ):
            kept.append(node)
            continue
        if node.op_type in ("OptionalGetElement", "OptionalHasElement"):
            _simplify_tensor_optional(node, types, opsets)
        result = _static_value(node, constants, types, opsets)
        if result is None:
            inputs = _constant_inputs(node, constants, opsets)
            results = None if inputs is None else _evaluate(node, inputs, opsets)
        else:
            results = [result]
        if results is None:
            kept.append(node)
            continue
        for value in results:
            constants[value.name] = value
            folded.append(value)

    if not folded:
        return 0
    node_count = len(graph.node)
    del graph.node[:]
    graph.node.extend(kept)
    graph.initializer.extend(folded)
    return node_count - len(kept)


def prune_unused_dropout_masks(graph: GraphProto) -> None:
    referenced = _referenced_names(graph)
    for node in graph.node:
        if (
            node.op_type == "Dropout"
            and normalize_domain(node.domain) == STANDARD_DOMAIN
            and len(node.output) == 2
            and node.output[1] not in referenced
        ):
            del node.output[1]


def prune_unused_initializers(graph: GraphProto) -> None:
    referenced = _referenced_names(graph)
    kept = [
        initializer
        for initializer in graph.initializer
        if initializer.name in referenced
    ]
    if len(kept) != len(graph.initializer):
        del graph.initializer[:]
        graph.initializer.extend(kept)


def prune_stale_value_info(graph: GraphProto) -> None:
    """Drop intermediate shapes for tensors no node produces any more."""
    produced = {name for node in graph.node for name in node.output if name}
    kept = [entry for entry in graph.value_info if entry.name in produced]
    if len(kept) != len(graph.value_info):
        del graph.value_info[:]
        graph.value_info.extend(kept)


def _constant_inputs(
    node: NodeProto,
    constants: Mapping[str, TensorProto],
    opsets: Mapping[str, int],
) -> list[TensorProto] | None:
    """Constant tensors the node reads, or None when it cannot be folded."""
    domain = normalize_domain(node.domain)
    if _unsafe_to_evaluate(node):
        return None
    # ONNX 1.22's E8M0 conversion rounds via float32 and treats saturated
    # infinity as NaN. Keep the same schema-based conversion as runtime inputs.
    if E8M0 is not None and domain == STANDARD_DOMAIN:
        if node.op_type == "Cast" and any(
            a.name == "to" and a.i == E8M0 for a in node.attribute
        ):
            return None
        if node.op_type == "CastLike" and len(node.input) == 2:
            target = constants.get(node.input[1])
            if target is not None and target.data_type == E8M0:
                return None
    if (
        domain == STANDARD_DOMAIN
        and node.op_type == "QuantizeLinear"
        and len(node.input) == 3
    ):
        # ml_dtypes may widen BF16 + FP6 to float32. Leave the shift in C
        # so constant and runtime inputs both use BF16 before the FP6 cast.
        scale = constants.get(node.input[1])
        zero = constants.get(node.input[2])
        if (
            scale is not None
            and scale.data_type == TensorProto.BFLOAT16
            and zero is not None
        ):
            fmt = BINARY_FORMATS.get(zero.data_type)
            if fmt is not None and fmt.bits == 6:
                return None
    opset_version = opsets.get(domain)
    if opset_version is None or not evaluator_is_version_faithful(
        domain, node.op_type, opset_version
    ):
        return None

    inputs: dict[str, TensorProto] = {}
    for name in (*node.input, *sorted(outer_scope_names(node))):
        if not name or name in inputs:
            continue
        constant = constants.get(name)
        # numpy_helper.to_array first builds a fixed-width Unicode array,
        # which strips trailing NULs from string elements.
        if constant is None or constant.data_type == TensorProto.STRING:
            return None
        inputs[name] = constant
    return list(inputs.values())


def _unsafe_to_evaluate(node: NodeProto, *, inlining: bool = False) -> bool:
    """Reject random draws and operations the evaluator cannot execute faithfully."""
    # The reference evaluator changes Adam's output dtype depending on the
    # step count and number of parameters. Keep the validated native kernels.
    if node.domain == OPTIMIZER_DOMAIN:
        return True
    if normalize_domain(node.domain) == STANDARD_DOMAIN:
        # Inlining copies nodes for native execution. The evaluator instead
        # misreads string Cast targets and may ignore recurrence direction,
        # clipping or per-batch lengths.
        if not inlining and (
            node.op_type in {"RNN", "GRU", "LSTM"}
            or (
                node.op_type == "Cast"
                and any(a.name == "to" and a.s for a in node.attribute)
            )
        ):
            return True
        # Earlier evaluators predate the Attention-23/24 masking errata.
        if node.op_type == "Attention" and any(node.input[3:]):
            return True
        # Older evaluators lose the sign of negative zero in exp(x) - 1
        # and overflow log(exp(x) + 1) even for finite inputs.
        if node.op_type in {"Celu", "Elu", "Selu", "Softplus"}:
            return True
        # Loop termination may depend on the body even for constant operands.
        # A tensor sequence must retain its item boundaries even when every
        # element has the same shape and numpy could stack it as one tensor.
        if node.op_type in NONDETERMINISTIC_OPS or node.op_type in {
            "Loop",
            "Scan",
            "Optional",
            "SequenceConstruct",
            "SequenceEmpty",
            "SplitToSequence",
        }:
            return True
        # Reference OneHot compares fractions instead of converting to int64,
        # and arithmetic selection can destroy signed zeros and infinities.
        if node.op_type == "OneHot":
            return True
        # Older ONNX evaluators wrap every coordinate in circular mode.
        if node.op_type == "TensorScatter" and any(
            a.name == "mode" and a.s == b"circular" for a in node.attribute
        ):
            return True
    return any(
        _unsafe_to_evaluate(inner, inlining=inlining)
        for graph in _subgraphs(node)
        for inner in graph.node
    )


def _simplify_tensor_optional(
    node: NodeProto, types: Mapping[str, TypeProto], opsets: Mapping[str, int]
) -> None:
    if normalize_domain(node.domain) != STANDARD_DOMAIN:
        return
    version = opsets.get(STANDARD_DOMAIN, 0)
    present = any(node.input)
    if (
        version < 15
        or node.attribute
        or node.overload
        or len(node.input) > 1
        or (not present and (version < 18 or node.op_type == "OptionalGetElement"))
        or len(node.output) != 1
        or not node.output[0]
    ):
        raise CompileError(f"Invalid {node.op_type} for opset {version}.")
    if present:
        operand = types.get(node.input[0])
        if operand is None or not operand.HasField("tensor_type"):
            return
        if version < 18:
            raise CompileError(f"{node.op_type} requires an optional before opset 18.")
        if node.op_type == "OptionalGetElement":
            node.op_type = "Identity"
            return
    # In opset 18 a plain tensor is present even when it has zero elements.
    value = helper.make_tensor("", TensorProto.BOOL, [], [present])
    node.CopyFrom(
        helper.make_node("Constant", [], node.output, name=node.name, value=value)
    )


def _static_value(
    node: NodeProto,
    constants: Mapping[str, TensorProto],
    types: Mapping[str, TypeProto],
    opsets: Mapping[str, int],
) -> TensorProto | None:
    """Exact tensor rules independent of the evaluator's versioned implementations."""
    if normalize_domain(node.domain) != STANDARD_DOMAIN or len(node.output) != 1:
        return None
    if node.op_type == "Constant" and len(node.attribute) == 1:
        attr = node.attribute[0]
        if attr.name == "value" and attr.t.data_type == TensorProto.STRING:
            result = TensorProto()
            result.CopyFrom(attr.t)
            result.name = node.output[0]
            return result
        if attr.name in ("value_string", "value_strings"):
            scalar = attr.name == "value_string"
            return TensorProto(
                name=node.output[0],
                data_type=TensorProto.STRING,
                dims=[] if scalar else [len(attr.strings)],
                string_data=[attr.s] if scalar else attr.strings,
            )
    if node.op_type not in _SHAPE_ONLY_OPS and node.op_type not in {
        "Identity",
        "Cast",
        "Mod",
        "Range",
    }:
        return None
    revision = _schema_revision(
        STANDARD_DOMAIN, node.op_type, opsets.get(STANDARD_DOMAIN, 0)
    )
    if revision is None:
        return None
    if node.op_type == "Mod" and revision in (10, 13, 28):
        return _integer_mod(node, constants, revision)
    if node.op_type == "Range" and revision == 11:
        return _integer_range(node, constants)
    if len(node.input) != 1:
        return None

    source = constants.get(node.input[0])
    output = node.output[0]
    attrs = {a.name: a for a in node.attribute}
    if node.op_type in _SHAPE_ONLY_OPS:
        shape = (
            tuple(source.dims)
            if source is not None
            else static_shape(types.get(node.input[0]))
        )
        if shape is None:
            return None
        if node.op_type == "Size":
            count = math.prod(shape)
            if count > 2**63 - 1:
                return None
            return from_array(np.array(count, dtype=np.int64), output)
        if attrs and revision < 15:
            return None
        start = attrs["start"].i if "start" in attrs else 0
        end = attrs["end"].i if "end" in attrs else len(shape)
        return from_array(np.array(shape[start:end], dtype=np.int64), output)
    if source is None:
        return None
    if node.op_type == "Identity" or (
        node.op_type == "Cast" and "to" in attrs and attrs["to"].i == source.data_type
    ):
        result = TensorProto()
        result.CopyFrom(source)
        result.name = output
        return result
    return None


def _integer_mod(
    node: NodeProto, constants: Mapping[str, TensorProto], revision: int
) -> TensorProto | None:
    # ONNX uses an unversioned Mod evaluator. The integer remainder needed
    # by shape expressions is exact even across the Mod-28 floating change.
    if len(node.input) != 2 or not all(name in constants for name in node.input):
        return None
    left, right = (constants[name] for name in node.input)
    if left.data_type != right.data_type or left.data_type not in C_TYPES:
        return None
    if helper.tensor_dtype_to_np_dtype(left.data_type).kind not in "iu":
        return None
    if (
        node.overload
        or len(node.attribute) > 1
        or any(
            a.name != "fmod" or a.type != AttributeProto.INT or a.i not in (0, 1)
            for a in node.attribute
        )
    ):
        raise CompileError("Invalid Mod attributes.")
    truncated = bool(node.attribute and node.attribute[0].i)
    try:
        x, y = to_array(left), to_array(right)
        if x.size and np.any(y == 0):
            raise CompileError("Integer Mod requires nonzero divisors.")
        if truncated and revision == 13:
            return None
        result = np.fmod(x, y) if truncated else np.remainder(x, y)
    except (TypeError, ValueError) as error:
        raise CompileError(f"Invalid constant Mod operands: {error}") from error
    return from_array(np.asarray(result), node.output[0])


def _integer_range(
    node: NodeProto, constants: Mapping[str, TensorProto]
) -> TensorProto | None:
    if len(node.input) != 3 or not all(name in constants for name in node.input):
        return None
    operands = [constants[name] for name in node.input]
    elem_type = operands[0].data_type
    if elem_type not in (TensorProto.INT16, TensorProto.INT32, TensorProto.INT64):
        return None
    if any(t.dims or t.data_type != elem_type for t in operands):
        return None
    try:
        start, limit, step = (int(to_array(t).item()) for t in operands)
    except (TypeError, ValueError):
        return None
    # Range-11's function body casts the difference and step to float32 to
    # compute the trip count. Keep both exactly representable and avoid overflow.
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    diff = limit - start
    if not step or max(abs(diff), abs(step)) > 2**24:
        return None
    if not np.iinfo(dtype).min <= diff <= np.iinfo(dtype).max:
        return None
    values = np.fromiter(range(start, limit, step), dtype=dtype)
    return from_array(values, node.output[0])


def _float_to_integer_target(node: NodeProto, inputs: list[TensorProto]) -> int | None:
    if not inputs or normalize_domain(node.domain) != STANDARD_DOMAIN:
        return None
    source = inputs[0].data_type
    if source not in FLOAT_TYPES and source not in BINARY_FORMATS and source != E8M0:
        return None
    if node.op_type == "Cast":
        target = next((a.i for a in node.attribute if a.name == "to"), 0)
    elif node.op_type == "CastLike" and len(inputs) == 2:
        target = inputs[1].data_type
    else:
        return None
    if target in SUBBYTE_INTS or (
        target in C_TYPES and target not in FLOAT_TYPES and target != TensorProto.BOOL
    ):
        return target
    return None


def _evaluate(
    node: NodeProto, inputs: list[TensorProto], opsets: Mapping[str, int]
) -> list[TensorProto] | None:
    outputs = [name for name in node.output if name]
    graph = helper.make_graph(
        [node],
        "constant_fold",
        [],
        [helper.make_empty_tensor_value_info(name) for name in outputs],
        initializer=inputs,
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid(domain, version) for domain, version in opsets.items()
        ],
    )
    try:
        target = _float_to_integer_target(node, inputs)
        if target is not None:
            values = np.trunc(to_array(inputs[0]).astype(np.float64))
            if not np.isfinite(values).all():
                return None
            dtype = helper.tensor_dtype_to_np_dtype(target)
            if target in SUBBYTE_INTS:
                # Match the runtime's low-bit policy across ml_dtypes releases.
                width, _ = SUBBYTE_INTS[target]
                encoded = np.asarray(values % (1 << width), dtype=np.uint8).view(dtype)
            else:
                bounds = np.iinfo(dtype)
                if np.any(values < bounds.min) or np.any(
                    values >= float(bounds.max + 1)
                ):
                    return None
                encoded = values.astype(dtype)
            return [from_array(np.asarray(encoded), outputs[0])]
        evaluate = ReferenceEvaluator(model)
        if (
            normalize_domain(node.domain) == STANDARD_DOMAIN
            and node.op_type
            in {
                "Div",
                "Pow",
                "Gemm",
                "ConvInteger",
                "QLinearConv",
                "ReduceMean",
                "ReduceL2",
                "ReduceLogSum",
                "ReduceLogSumExp",
            }
            and inputs
            and helper.tensor_dtype_to_np_dtype(inputs[0].data_type).kind in "iu"
        ):
            if node.op_type in {"ReduceL2", "ReduceLogSum", "ReduceLogSumExp"}:
                # The evaluator can silently cast NaN or infinity to an
                # integer. Keep the native domain and narrowing checks.
                return None
            if node.op_type == "Div":
                # Some evaluators divide in float first. Correct floor division
                # toward zero without losing any low bits of the quotient.
                x, y = to_array(inputs[0]), to_array(inputs[-1])
                with np.errstate(divide="raise", over="raise"):
                    quotient, remainder = np.divmod(x, y)
                if x.dtype.kind == "i":
                    quotient = quotient + ((quotient < 0) & (remainder != 0))
                return [from_array(np.asarray(quotient), outputs[0])]
            if node.op_type == "ReduceMean":
                # A singleton mean is an identity. The reference round trip
                # through double loses low bits or even overflows for int64.
                values = to_array(inputs[0])
                if values.dtype.itemsize == 8 and (
                    int(values.max(initial=0)) > 2**53
                    or int(values.min(initial=0)) < -(2**53)
                ):
                    return None
            # Gemm scales integer dot products through double, losing low bits
            # on int64. Unsigned fractional casts can also silently wrap.
            if node.op_type == "Gemm":
                attrs = {a.name: a.f for a in node.attribute}
                scales = (attrs.get("alpha", 1.0), attrs.get("beta", 1.0))
                # Only fold if both products and their sum are exact in double.
                if (
                    inputs[0].data_type not in (TensorProto.INT32, TensorProto.UINT32)
                    or not all(scale.is_integer() for scale in scales)
                    or sum(map(abs, scales)) * (2**32 - 1) > 2**53
                ):
                    return None
            # Integer convolution uses a floating intermediate in the reference.
            # Invalid narrowing must reach the native checks.
            with np.errstate(invalid="raise", divide="raise", over="raise"):
                results = evaluate.run(None, {})
        else:
            results = evaluate.run(None, {})
        folded = [
            from_array(np.asarray(value), name) for name, value in zip(outputs, results)
        ]
    except Exception:
        return None
    return folded


def outer_scope_names(node: NodeProto) -> set[str]:
    """Names a node's subgraphs read from the enclosing graph."""
    names: set[str] = set()
    for subgraph in _subgraphs(node):
        names |= free_names(subgraph)
    return names


def free_names(graph: GraphProto) -> set[str]:
    bound = {entry.name for entry in graph.input} | {
        initializer.name for initializer in graph.initializer
    }
    free: set[str] = set()
    for node in graph.node:
        free |= {name for name in node.input if name and name not in bound}
        free |= {name for name in outer_scope_names(node) if name not in bound}
        bound |= {name for name in node.output if name}
    free.update(entry.name for entry in graph.output if entry.name not in bound)
    return free


def _referenced_names(graph: GraphProto) -> set[str]:
    names = {entry.name for entry in graph.output}
    for node in graph.node:
        names |= {name for name in node.input if name}
        names |= outer_scope_names(node)
    return names


def _subgraphs(node: NodeProto) -> Iterator[GraphProto]:
    for attribute in node.attribute:
        if attribute.type == AttributeProto.GRAPH:
            yield attribute.g
        elif attribute.type == AttributeProto.GRAPHS:
            yield from attribute.graphs


def _schema_revision(domain: str, op_type: str, opset_version: int) -> int | None:
    try:
        return onnx.defs.get_schema(op_type, opset_version, domain).since_version
    except onnx.defs.SchemaError:
        return None


@lru_cache(maxsize=None)
def _latest_revision(domain: str, op_type: str) -> int | None:
    revisions = [
        schema.since_version
        for schema in onnx.defs.get_all_schemas_with_history()
        if schema.name == op_type and schema.domain == domain
    ]
    return max(revisions) if revisions else None


@lru_cache(maxsize=None)
def _implemented_revisions(domain: str, op_type: str) -> frozenset[int] | None:
    """Opset versions the reference evaluator implements separately, or None if it has no
    implementation for the op at all (it may still expand a function body, whose semantics
    this check cannot vouch for)."""
    if domain == STANDARD_DOMAIN:
        registry = _standard_implementations()
    elif domain == ML_DOMAIN:
        registry = _ml_implementations()
    else:
        return None
    implementations = registry.get(op_type)
    if implementations is None:
        return None
    return frozenset(version for version in implementations if isinstance(version, int))
