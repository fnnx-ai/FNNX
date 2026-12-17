"""ONNX-ML scalar maps, bounded by the vocabulary or the output tensor."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from string import Template

import numpy as np
from onnx import GraphProto, NodeProto, TensorProto as T, defs, helper

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.dtypes import c_type, element_size, numpy_dtype_name
from fnnx.extras.compilers.c.onnx.kernels import (
    CFunction,
    ConstantData,
    NodeContext,
    NodeEmission,
    ScratchBuffer,
    constant_data,
    register_kernel,
)
from fnnx.extras.compilers.c.onnx.loader import ML_DOMAIN
from fnnx.extras.compilers.c.onnx.ops.axes import checked_call, kernel_name
from fnnx.extras.compilers.c.onnx.ops.casts import integer_range
from fnnx.extras.compilers.c.onnx.ops.logic import string_equal
from fnnx.extras.compilers.c.onnx.shapes import _set_tensor_type


@dataclass(frozen=True)
class _Layout:
    mode: str
    dtype: int
    width: int | None
    vocabulary: tuple[int | bytes, ...] = ()


def _layout(node: NodeProto, key: int, value: int) -> _Layout:
    schema = defs.get_schema(node.op_type, 1, ML_DOMAIN)
    attrs = {a.name: a for a in node.attribute}
    if len(attrs) != len(node.attribute) or any(
        name not in schema.attributes or a.type != schema.attributes[name].type
        for name, a in attrs.items()
    ):
        raise CompileError(f"{node.op_type} has an invalid or repeated attribute.")
    if node.op_type == "DictVectorizer":
        if key not in (T.INT64, T.STRING) or value not in (
            T.FLOAT,
            T.DOUBLE,
            T.STRING if key == T.INT64 else T.INT64,
        ):
            raise CompileError("DictVectorizer requires a supported scalar map.")
        name = "int64_vocabulary" if key == T.INT64 else "string_vocabulary"
        if set(attrs) != {name}:
            raise CompileError(f"DictVectorizer requires only `{name}`.")
        vocab = tuple(helper.get_attribute_value(attrs[name]))
        if len(set(vocab)) != len(vocab):
            raise CompileError("DictVectorizer vocabulary keys must be unique.")
        return _Layout("vocabulary", value, len(vocab), vocab)

    if key != T.INT64 or value not in (T.FLOAT, T.STRING):
        raise CompileError("CastMap requires int64 keys and float or string values.")
    cast = attrs["cast_to"].s if "cast_to" in attrs else b"TO_FLOAT"
    dtype = {b"TO_INT64": T.INT64, b"TO_FLOAT": T.FLOAT, b"TO_STRING": T.STRING}.get(
        cast
    )
    if dtype is None or (value == T.STRING) != (dtype == T.STRING):
        raise CompileError("CastMap supports numeric casts and string passthrough.")
    mode = attrs["map_form"].s if "map_form" in attrs else b"DENSE"
    if mode == b"DENSE":
        return _Layout("dense", dtype, None)
    if mode != b"SPARSE":
        raise CompileError("CastMap map_form must be DENSE or SPARSE.")
    width = attrs["max_map"].i if "max_map" in attrs else 1
    if width < 0:
        raise CompileError("CastMap max_map cannot be negative.")
    return _Layout("sparse", dtype, width)


def infer_map_outputs(
    graph: GraphProto, bindings: Mapping[str, int], declared: GraphProto
) -> dict[str, int]:
    """Complete scalar-map result types before downstream ONNX shape inference."""
    applied: dict[str, int] = {}
    maps = {v.name: v.type.map_type for v in graph.input if v.type.HasField("map_type")}
    for node in graph.node:
        if node.domain != ML_DOMAIN or node.op_type not in (
            "CastMap",
            "DictVectorizer",
        ):
            continue
        if len(node.input) != 1 or len(node.output) != 1 or not node.output[0]:
            raise CompileError(f"{node.op_type} requires one input and one output.")
        source = maps.get(node.input[0])
        if source is None or not source.value_type.HasField("tensor_type"):
            raise CompileError(f"{node.op_type} requires a scalar map input.")
        value = source.value_type.tensor_type
        if value.shape.dim:
            raise CompileError(f"{node.op_type} requires scalar map values.")
        layout = _layout(node, source.key_type, value.elem_type)
        name = node.output[0]
        width, rank = layout.width, None
        for entry in (*declared.output, *declared.value_info):
            if entry.name != name or not entry.HasField("type"):
                continue
            tensor = entry.type.tensor_type
            if not entry.type.HasField("tensor_type") or tensor.elem_type not in (
                0,
                layout.dtype,
            ):
                raise CompileError(
                    f"{node.op_type} output type conflicts with its map."
                )
            if not tensor.HasField("shape"):
                continue
            dims: list[int | None] = []
            for dim in tensor.shape.dim:
                if dim.HasField("dim_param") and dim.dim_param in bindings:
                    applied[dim.dim_param] = bindings[dim.dim_param]
                    dims.append(bindings[dim.dim_param])
                else:
                    dims.append(dim.dim_value if dim.HasField("dim_value") else None)
            if (
                len(dims) not in (1, 2)
                or rank not in (None, len(dims))
                or (len(dims) == 2 and dims[0] not in (None, 1))
            ):
                raise CompileError(
                    f"{node.op_type} requires output shape [N] or [1,N]."
                )
            rank = len(dims)
            count = dims[-1]
            if count is not None:
                if not 0 <= count <= sys.maxsize or width not in (None, count):
                    raise CompileError(
                        f"{node.op_type} output width conflicts with its map."
                    )
                width = count
        if width is None:
            raise CompileError(
                "Dense CastMap requires a fixed output width or a bound dimension."
            )
        largest = max(
            element_size(source.key_type),
            element_size(value.elem_type),
            element_size(layout.dtype),
        )
        if width > sys.maxsize // largest:
            raise CompileError(f"{node.op_type} width exceeds the static buffer limit.")
        shape = [width] if rank == 1 else [1, width]
        _set_tensor_type(
            graph, name, helper.make_tensor_type_proto(layout.dtype, shape)
        )
    return applied


_MAP = Template("""\
static int $name($output* out, const fnnx_map_view* map, size_t width,
                $scratch* work$vocabulary)
{
    size_t i;
    if (!map || map->count $limit width || (width && (!out || !work)) ||
        (map->count && (!map->keys || !map->values)) ||
        map->count > SIZE_MAX / sizeof($key) || map->count > SIZE_MAX / sizeof($value)) return 1;
    const $key* keys = (const $key*)map->keys;
    const $value* values = (const $value*)map->values;
$initialize    for (i = 0; i < map->count; ++i) {
        size_t pos;
$validate$position
        out[pos] = $read;
    }
    return 0;
}""")


# Each insertion reads only the prefix initialized by earlier insertions.
_DENSE = """\
        pos = i;
        while (pos && work[pos - 1] > keys[i]) {
            work[pos] = work[pos - 1];
            out[pos] = out[pos - 1];
            --pos;
        }
        if (pos && work[pos - 1] == keys[i]) return 1;
        work[pos] = keys[i];"""

_SPARSE = """\
        if (keys[i] < 0 || (uint64_t)keys[i] >= width) return 1;
        pos = (size_t)keys[i];"""


def _map_kernel(context: NodeContext) -> NodeEmission:
    source, result = context.require_input(0), context.require_output(0)
    if source.map_key is None or len(context.inputs) != 1 or len(context.outputs) != 1:
        raise CompileError(f"Node `{context.label}` requires one map and one output.")
    layout = _layout(context.node, source.map_key, source.elem_type)
    width = result.elem_count if layout.width is None else layout.width
    if result.elem_type != layout.dtype or result.shape not in ((width,), (1, width)):
        raise CompileError(f"Node `{context.label}` has an incompatible map output.")
    key, value = c_type(source.map_key), c_type(source.elem_type)
    output = c_type(result.elem_type)
    name = kernel_name(context, layout.mode, key, value, output)
    dense = layout.mode == "dense"
    scratch = ScratchBuffer(
        f"{name}_work", T.INT64 if dense else T.UINT8, width, call_local=True
    )
    args = [result.expr, source.expr, str(width), scratch.symbol]
    validate = ""
    for elem, array in ((source.map_key, "keys"), (source.elem_type, "values")):
        if elem == T.STRING:
            validate += (
                f"        if ({array}[i].length > PTRDIFF_MAX || "
                f"({array}[i].length && !{array}[i].data)) return 1;\n"
            )
    read = "values[i]"
    if source.elem_type != layout.dtype:
        validate += f"        if (!({integer_range(layout.dtype, read)})) return 1;\n"
        read = f"({output})values[i]"
    vocabulary = ""
    constants: tuple[ConstantData, ...] = ()
    initialize = ""
    position = _DENSE
    if not dense:
        initialize = (
            "    for (i = 0; i < width; ++i) {\n"
            f"        out[i] = ({output}){{0}};\n"
            "        work[i] = 0;\n"
            "    }\n"
        )
        position = _SPARSE
        if layout.mode == "vocabulary":
            data = np.array(layout.vocabulary, dtype=numpy_dtype_name(source.map_key))
            table, symbol = constant_data(context, "vocabulary", data)
            constants = (table,)
            vocabulary = f", const {key}* vocabulary"
            args.append(symbol)
            match = (
                string_equal("keys[i]", "vocabulary[pos]")
                if source.map_key == T.STRING
                else "keys[i] == vocabulary[pos]"
            )
            position = f"        for (pos = 0; pos < width; ++pos) if ({match}) break;"
        position += (
            "\n        if (pos == width || work[pos]) return 1;\n        work[pos] = 1;"
        )
    definition = _MAP.substitute(
        name=name,
        output=output,
        key=key,
        value=value,
        scratch=c_type(scratch.elem_type),
        vocabulary=vocabulary,
        limit="!=" if dense else ">",
        initialize=initialize,
        validate=validate,
        position=position,
        read=read,
    )
    return NodeEmission(
        functions=(CFunction(name, definition),),
        statements=(checked_call(context, name, args),),
        scratch=(scratch,),
        constants=constants,
    )


register_kernel(ML_DOMAIN, "DictVectorizer", (1,), _map_kernel)
register_kernel(ML_DOMAIN, "CastMap", (1,), _map_kernel)
