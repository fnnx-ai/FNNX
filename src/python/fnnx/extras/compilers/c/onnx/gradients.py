"""Expand first derivatives of scalar losses into checked standard ONNX nodes."""

from __future__ import annotations

import math
from collections.abc import Iterator
from itertools import count

import onnx
from onnx import GraphProto, ModelProto, NodeProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.branches import graph_names
from fnnx.extras.compilers.c.onnx.loader import OPTIMIZER_DOMAIN
from fnnx.extras.compilers.c.onnx.shapes import static_shape, tensor_types

_BINARY = {"Add", "Sub", "Mul", "Div"}
_REDUCE = {"ReduceSum", "ReduceMean"}
_UNARY = {
    "Identity",
    "Neg",
    "Exp",
    "Log",
    "Sin",
    "Cos",
    "Sqrt",
    "Tanh",
    "Sigmoid",
    "Reciprocal",
    "Transpose",
}
_Shape = tuple[int, ...]


def _gradient(node: NodeProto) -> bool:
    return node.domain == OPTIMIZER_DOMAIN and node.op_type == "Gradient"


def lower_gradients(model: ModelProto) -> ModelProto:
    if not any(map(_gradient, model.graph.node)):
        return model
    versions = [i.version for i in model.opset_import if i.domain == OPTIMIZER_DOMAIN]
    standard = [i.version for i in model.opset_import if not i.domain]
    if (
        versions != [1]
        or len(standard) != 1
        or not 12 <= standard[0] <= min(27, onnx.defs.onnx_opset_version())
        or model.ir_version < 4
        or model.functions
        or model.training_info
        or model.graph.sparse_initializer
        or sum(map(_gradient, model.graph.node)) > 32
    ):
        raise CompileError(
            "Gradient requires preview training opset 1 and a supported plain ONNX graph."
        )
    try:
        onnx.checker.check_model(model, full_check=True, check_custom_domain=True)
        inferred = onnx.shape_inference.infer_shapes(
            model, check_type=True, strict_mode=True
        )
        _Reverse(inferred.graph, standard[0]).expand()
        onnx.checker.check_model(inferred, full_check=True, check_custom_domain=True)
        return inferred
    except CompileError:
        raise
    except Exception as error:
        raise CompileError(f"Could not validate Gradient graph: {error}") from error


def _data(node: NodeProto) -> list[str]:
    return list(node.input[:1] if node.op_type in _REDUCE else node.input)


class _Reverse:
    def __init__(self, graph: GraphProto, version: int) -> None:
        self.graph = graph
        self.version = version
        self.types = tensor_types(graph)
        self.inputs = {t.name for t in graph.input}
        self.constants = {t.name: t for t in graph.initializer}
        used = set(graph_names(graph))
        self.fresh: Iterator[str] = (
            name for i in count() if (name := f"adjoint_{i}") not in used
        )
        self.nodes: list[NodeProto] = []
        self.dtype: int = TensorProto.FLOAT
        self.remaining = 8192

    def expand(self) -> None:
        prefix: list[NodeProto] = []
        for node in self.graph.node:
            if _gradient(node):
                self._differentiate(node, prefix)
            else:
                self.nodes.append(node)
            # Trace only the original forward graph, never a generated adjoint.
            prefix.append(node)
        del self.graph.node[:]
        self.graph.node.extend(self.nodes)

    def _shape(self, name: str) -> _Shape:
        tp = self.types.get(name)
        shape = static_shape(tp)
        if (
            tp is None
            or shape is None
            or 0 in shape
            or tp.tensor_type.elem_type != self.dtype
        ):
            raise CompileError(
                f"Gradient needs fixed nonempty tensors of one floating type at `{name}`."
            )
        return shape

    def _new(self) -> str:
        self.remaining -= 1
        if self.remaining < 0:
            raise CompileError("Gradient expansion exceeds the static export limit.")
        return next(self.fresh)

    def _op(self, kind: str, *inputs: str, **attrs: int | _Shape) -> str:
        name = self._new()
        node = helper.make_node(kind, inputs, [name])
        node.attribute.extend(helper.make_attribute(k, v) for k, v in attrs.items())
        self.nodes.append(node)
        return name

    def _constant(self, value: int | _Shape) -> str:
        name = self._new()
        tensor = (
            helper.make_tensor(name, TensorProto.INT64, [len(value)], value)
            if isinstance(value, tuple)
            else helper.make_tensor(name, self.dtype, [], [value])
        )
        self.graph.initializer.append(tensor)
        return name

    def _trace(
        self, prefix: list[NodeProto], target: str, variables: set[str]
    ) -> list[NodeProto]:
        needed = {target}
        reverse: list[NodeProto] = []
        for node in reversed(prefix):
            if needed.isdisjoint(node.output):
                continue
            kind = node.op_type
            if node.domain or node.overload or len(node.output) != 1:
                raise CompileError(f"Gradient cannot differentiate `{kind}`.")
            needed.remove(node.output[0])
            self._shape(node.output[0])
            if kind == "Constant":
                continue
            if kind not in _UNARY | _BINARY | _REDUCE | {"MatMul"}:
                raise CompileError(f"Gradient cannot differentiate `{kind}`.")
            if kind in _REDUCE and len(node.input) > 1 and node.input[1]:
                axes = self.constants.get(node.input[1])
                if axes is None or len(axes.dims) != 1 or node.input[1] in self.inputs:
                    raise CompileError("Gradient requires fixed reduction axes.")
            needed.update(_data(node))
            reverse.append(node)
        if (
            not variables <= needed <= self.inputs | self.constants.keys()
            or (needed & self.inputs) - variables
        ):
            raise CompileError(
                "Gradient variables must be independent leaves specifying all runtime dependencies."
            )
        for name in needed:
            self._shape(name)
        return reverse

    def _differentiate(self, node: NodeProto, prefix: list[NodeProto]) -> None:
        attrs = {a.name: a for a in node.attribute}
        xs = [v.decode() for v in attrs["xs"].strings]
        zs = [v.decode() for v in attrs["zs"].strings] if "zs" in attrs else []
        target = attrs["y"].s.decode()
        variables = [*xs, *zs]
        if (
            node.overload
            or not xs
            or not all(variables)
            or len(set(variables)) != len(variables)
            or variables != list(node.input)
            or len(node.output) > len(xs)
            or not any(node.output)
            or target not in self.types
        ):
            raise CompileError(
                "Gradient requires distinct named variables evaluated at their original inputs."
            )
        self.dtype = self.types[target].tensor_type.elem_type
        if self.dtype not in (TensorProto.FLOAT, TensorProto.DOUBLE) or self._shape(
            target
        ):
            raise CompileError("Gradient supports only float or double scalar targets.")
        reverse = self._trace(prefix, target, set(variables))
        active = {x for x, output in zip(xs, node.output) if output}
        for forward in reversed(reverse):
            if not active.isdisjoint(_data(forward)):
                active.add(forward.output[0])
        seed = self._constant(1)
        adjoints = {target: seed}
        for forward in reverse:
            output = forward.output[0]
            if output not in adjoints:
                continue
            for index, name in enumerate(_data(forward)):
                if name in active:
                    delta = self._pullback(forward, index, adjoints[output], seed)
                    if name in adjoints:
                        delta = self._op("Add", adjoints[name], delta)
                    adjoints[name] = delta
        for name, result in zip(xs, node.output):
            if result:
                self.nodes.append(
                    helper.make_node("Identity", [adjoints[name]], [result])
                )

    def _unbroadcast(self, grad: str, shape: _Shape, result: _Shape) -> str:
        if result == shape:
            return grad
        if not shape:
            return self._op("ReduceSum", grad, keepdims=0)
        leading = len(result) - len(shape)
        padded = (1,) * leading + shape
        axes = tuple(i for i, size in enumerate(padded) if size != result[i])
        if axes:
            if self.version < 13:
                grad = self._op("ReduceSum", grad, axes=axes, keepdims=1)
            else:
                grad = self._op("ReduceSum", grad, self._constant(axes), keepdims=1)
        if leading:
            grad = self._op("Reshape", grad, self._constant(shape))
        return grad

    def _reduction(self, node: NodeProto, grad: str) -> str:
        shape = self._shape(node.input[0])
        rank = len(shape)
        attrs = {a.name: a for a in node.attribute}
        axes = tuple(attrs["axes"].ints) if "axes" in attrs else ()
        if len(node.input) > 1 and node.input[1]:
            tensor = self.constants[node.input[1]]
            axes = tuple(int(v) for v in numpy_helper.to_array(tensor))
        if not axes:
            if not rank or (
                "noop_with_empty_axes" in attrs and attrs["noop_with_empty_axes"].i
            ):
                return grad
            axes = tuple(range(rank))
        if any(not -rank <= i < rank for i in axes) or len(
            {i % rank for i in axes}
        ) != len(axes):
            raise CompileError("Gradient requires distinct in-range reduction axes.")
        reduced = {i % rank for i in axes}
        kept = tuple(1 if i in reduced else s for i, s in enumerate(shape))
        if kept != self._shape(node.output[0]):
            grad = self._op("Reshape", grad, self._constant(kept))
        if node.op_type == "ReduceMean":
            grad = self._op(
                "Div", grad, self._constant(math.prod(shape[i] for i in reduced))
            )
        return self._op("Expand", grad, self._constant(shape))

    def _pullback(self, node: NodeProto, index: int, grad: str, one: str) -> str:
        op = self._op
        kind = node.op_type
        x, y = node.input[0], node.output[0]
        if kind in _REDUCE:
            return self._reduction(node, grad)
        if kind == "MatMul":
            if any(len(self._shape(name)) != 2 for name in node.input):
                raise CompileError("Gradient of MatMul requires two matrices.")
            other = op("Transpose", node.input[1 - index], perm=(1, 0))
            return op("MatMul", other, grad) if index else op("MatMul", grad, other)
        if kind in _BINARY:
            if kind == "Sub" and index:
                grad = op("Neg", grad)
            elif kind == "Mul":
                grad = op("Mul", grad, node.input[1 - index])
            elif kind == "Div":
                grad = op("Div", grad, node.input[1])
                if index:
                    grad = op("Neg", op("Mul", grad, y))
            return self._unbroadcast(
                grad, self._shape(node.input[index]), self._shape(y)
            )
        if kind == "Identity":
            return grad
        if kind == "Transpose":
            perm = next(
                (list(a.ints) for a in node.attribute if a.name == "perm"), None
            )
            if perm is None:
                return op("Transpose", grad)
            if sorted(perm) != list(range(len(self._shape(x)))):
                raise CompileError("Invalid Gradient transpose permutation.")
            return op(
                "Transpose", grad, perm=tuple(perm.index(i) for i in range(len(perm)))
            )
        if kind == "Neg":
            return op("Neg", grad)
        if kind == "Exp":
            return op("Mul", grad, y)
        if kind == "Log":
            return op("Div", grad, x)
        if kind == "Sin":
            return op("Mul", grad, op("Cos", x))
        if kind == "Cos":
            return op("Neg", op("Mul", grad, op("Sin", x)))
        if kind == "Sqrt":
            return op("Div", grad, op("Add", y, y))
        if kind == "Tanh":
            return op("Mul", grad, op("Sub", one, op("Mul", y, y)))
        if kind == "Sigmoid":
            return op("Mul", grad, op("Mul", y, op("Sub", one, y)))
        if kind == "Reciprocal":
            return op("Neg", op("Mul", grad, op("Mul", y, y)))
        raise CompileError(f"Gradient cannot differentiate `{kind}`.")
