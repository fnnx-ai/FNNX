from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

pytest.importorskip("onnx")

from onnx import (
    ModelProto,
    NodeProto,
    TensorProto,
    ValueInfoProto,
    helper,
    numpy_helper,
)

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.loader import (
    OPTIMIZER_DOMAIN,
    load_model,
    resolve_opsets,
)

_Shape = tuple[int, ...]
_Feeds = dict[str, NDArray[np.float64]]


def _model(
    inputs: dict[str, _Shape],
    nodes: list[NodeProto],
    xs: list[str],
    *,
    version: int = 18,
    zs: tuple[str, ...] = (),
    skip: tuple[str, ...] = (),
    initializers: tuple[TensorProto, ...] = (),
) -> ModelProto:
    def tensor(name: str, shape: _Shape) -> ValueInfoProto:
        return helper.make_tensor_value_info(name, TensorProto.DOUBLE, shape)

    derivative = helper.make_node(
        "Gradient",
        [*xs, *zs],
        ["" if x in skip else "d_" + x for x in xs],
        domain=OPTIMIZER_DOMAIN,
        y="loss",
        xs=xs,
    )
    if zs:
        derivative.attribute.append(helper.make_attribute("zs", zs))
    graph = helper.make_graph(
        [*nodes, derivative],
        "objective",
        [tensor(name, shape) for name, shape in inputs.items()],
        [
            tensor("loss", ()),
            *(tensor("d_" + x, inputs[x]) for x in xs if x not in skip),
        ],
        initializer=initializers,
    )
    return helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", version),
            helper.make_opsetid(OPTIMIZER_DOMAIN, 1),
        ],
    )


def _finite_difference(
    tmp_path: Path,
    model: ModelProto,
    feeds: _Feeds,
    objective: Callable[[_Feeds], float],
) -> None:
    serialized = model.SerializeToString()
    checked = load_model(model)
    assert checked.opsets.keys() == {""}
    assert all(not n.domain for n in checked.model.graph.node)
    result = compile_onnx(model, tmp_path).load().run(feeds)
    assert model.SerializeToString() == serialized
    np.testing.assert_allclose(result["loss"], objective(feeds), rtol=2e-13, atol=1e-14)
    for key in result:
        if key == "loss":
            continue
        name = key.removeprefix("d_")
        arg = feeds[name]
        expected = np.empty_like(arg)
        for index in np.ndindex(arg.shape):
            delta = np.zeros_like(arg)
            delta[index] = 1e-5
            above = objective({**feeds, name: arg + delta})
            below = objective({**feeds, name: arg - delta})
            expected[index] = (above - below) / 2e-5
        assert result[key].shape == expected.shape
        np.testing.assert_allclose(result[key], expected, rtol=2e-7, atol=2e-9)


@pytest.mark.parametrize("version", [12, 13, 18, 22])
def test_matrix_loss_with_fanout_and_fixed_inputs(tmp_path: Path, version: int) -> None:
    shapes = {"samples": (3, 5), "weight": (5, 2), "bias": (2,), "labels": (3, 2)}
    model = _model(
        shapes,
        [
            helper.make_node("MatMul", ["samples", "weight"], ["product"]),
            helper.make_node("Add", ["product", "bias"], ["adjoint_0"]),
            helper.make_node("Tanh", ["adjoint_0"], ["predicted"]),
            helper.make_node("Sub", ["predicted", "labels"], ["residual"]),
            helper.make_node("Mul", ["residual", "residual"], ["squared"]),
            helper.make_node("Add", ["squared", "predicted"], ["both"]),
            helper.make_node("ReduceMean", ["both"], ["loss"], keepdims=0),
        ],
        ["bias", "weight", "samples"],
        zs=("labels",),
        version=version,
    )
    rng = np.random.default_rng(108)
    feeds = {k: rng.normal(size=s) for k, s in shapes.items()}

    def objective(values: _Feeds) -> float:
        pred = np.tanh(values["samples"] @ values["weight"] + values["bias"])
        return float(np.mean((pred - values["labels"]) ** 2 + pred))

    _finite_difference(tmp_path, model, feeds, objective)


@pytest.mark.parametrize("version", [12, 18])
@pytest.mark.parametrize("rows,cols", [(1, 3), (2, 1), (2, 4)])
def test_partial_reductions_and_multiple_broadcasts(
    tmp_path: Path, version: int, rows: int, cols: int
) -> None:
    shapes = {"a": (rows, 1, 1), "b": (3, cols), "c": ()}
    axes = (-1, 0)
    initializers: tuple[TensorProto, ...] = ()
    if version == 12:
        reduce = helper.make_node("ReduceMean", ["p"], ["m"], axes=axes, keepdims=0)
    else:
        initializers = (numpy_helper.from_array(np.array(axes, np.int64), "dims"),)
        reduce = helper.make_node("ReduceMean", ["p", "dims"], ["m"], keepdims=0)
    model = _model(
        shapes,
        [
            helper.make_node("Div", ["a", "b"], ["ratio"]),
            helper.make_node("Sub", ["c", "ratio"], ["x"]),
            helper.make_node("Transpose", ["x"], ["p"], perm=[1, 2, 0]),
            reduce,
            helper.make_node("Mul", ["m", "m"], ["squares"]),
            helper.make_node("ReduceSum", ["squares"], ["loss"], keepdims=0),
        ],
        list(shapes),
        version=version,
        initializers=initializers,
    )
    rng = np.random.default_rng(73)
    feeds = {k: rng.uniform(0.5, 1.5, size=s) for k, s in shapes.items()}

    def objective(v: _Feeds) -> float:
        return float(np.sum(np.mean(v["c"] - v["a"] / v["b"], axis=(0, 1)) ** 2))

    _finite_difference(tmp_path, model, feeds, objective)


def test_partial_outputs_and_smooth_scalar_ops(tmp_path: Path) -> None:
    ops = (
        "Identity",
        "Log",
        "Sin",
        "Cos",
        "Neg",
        "Exp",
        "Sqrt",
        "Reciprocal",
        "Sigmoid",
    )
    nodes = [helper.make_node("Add", ["u", "v"], ["x0"])]
    for i, op in enumerate(ops):
        nodes.append(helper.make_node(op, [f"x{i}"], [f"x{i + 1}"]))
    nodes.append(helper.make_node("Mul", [f"x{len(ops)}", "v"], ["loss"]))
    model = _model({"u": (), "v": ()}, nodes, ["u", "v"], skip=("u",))

    def objective(v: _Feeds) -> float:
        z = np.sqrt(np.exp(-np.cos(np.sin(np.log(v["u"] + v["v"])))))
        return float(v["v"] / (1 + np.exp(-1 / z)))

    _finite_difference(
        tmp_path, model, {"u": np.array(0.2), "v": np.array(1.7)}, objective
    )


@pytest.mark.parametrize(
    "case",
    [
        "unsupported",
        "non_scalar",
        "disconnected",
        "missing",
        "unknown",
        "substitution",
        "duplicate",
        "version",
        "no_import",
        "overload",
        "local",
        "training_info",
        "result_shape",
        "result_dtype",
        "input_dtype",
        "dynamic",
        "extra_attr",
        "higher_order",
        "nested",
        "after",
    ],
)
def test_unsupported_gradients_fail_closed(case: str) -> None:
    model = _model(
        {"a": (), "b": ()}, [helper.make_node("Mul", ["a", "b"], ["loss"])], ["a", "b"]
    )
    g = model.graph
    op, grad = g.node
    attrs = {a.name: a for a in grad.attribute}
    if case == "unsupported":
        op.op_type = "Pow"
    elif case == "non_scalar":
        for info in (g.input[0], g.output[0], g.output[1]):
            info.type.tensor_type.shape.dim.add(dim_value=2)
    elif case == "disconnected":
        op.input[1] = "a"
    elif case == "missing":
        del grad.input[1]
        del attrs["xs"].strings[1]
        del grad.output[1]
        del g.output[-1]
    elif case == "unknown":
        attrs["y"].s = b"phantom"
    elif case == "substitution":
        grad.input[:] = ["b", "a"]
    elif case == "duplicate":
        grad.input[1] = "a"
        attrs["xs"].strings[1] = b"a"
    elif case == "version":
        model.opset_import[1].version = 2
    elif case == "no_import":
        del model.opset_import[1]
    elif case == "overload":
        grad.overload = "local"
    elif case == "local":
        model.functions.add(name="Gradient", domain=OPTIMIZER_DOMAIN)
    elif case == "training_info":
        model.training_info.add()
    elif case == "result_shape":
        g.output[1].type.tensor_type.shape.dim.add(dim_value=1)
    elif case == "result_dtype":
        g.output[1].type.tensor_type.elem_type = TensorProto.FLOAT
    elif case == "input_dtype":
        for info in (*g.input, *g.output):
            info.type.tensor_type.elem_type = TensorProto.INT64
    elif case == "dynamic":
        g.input[0].type.tensor_type.shape.dim.add(dim_param="length")
    elif case == "extra_attr":
        grad.attribute.append(helper.make_attribute("unexpected", 3))
    elif case == "higher_order":
        g.node.append(
            helper.make_node(
                "Gradient",
                ["a", "b"],
                ["second"],
                xs=["a", "b"],
                y="d_a",
                domain=OPTIMIZER_DOMAIN,
            )
        )
    elif case == "nested":
        attrs["y"].s = b"conditional"
        g.initializer.append(numpy_helper.from_array(np.array(True), "cond"))
        branch = helper.make_graph(
            [helper.make_node("Neg", ["loss"], ["val"])],
            "branch",
            [],
            [helper.make_tensor_value_info("val", TensorProto.DOUBLE, ())],
        )
        g.node.insert(
            1,
            helper.make_node(
                "If", ["cond"], ["conditional"], then_branch=branch, else_branch=branch
            ),
        )
    else:
        del g.node[:]
        g.node.extend([grad, op])
    with pytest.raises(CompileError):
        load_model(model)
    with pytest.raises(CompileError):
        resolve_opsets(model)


def test_shared_objectives_and_initializers(tmp_path: Path) -> None:
    weight = np.array([0.75, -1.5, 0.125], np.float32)
    model = _model(
        {"x": (3,), "w": (3,)},
        [
            helper.make_node("Mul", ["x", "w"], ["product"]),
            helper.make_node("ReduceSum", ["product"], ["total"], keepdims=0),
            helper.make_node("Mul", ["total", "total"], ["loss"]),
        ],
        ["x", "w"],
        initializers=(numpy_helper.from_array(weight, "w"),),
    )
    graph = model.graph
    del graph.input[1]
    graph.node.append(
        helper.make_node(
            "Gradient", ["x"], ["slope"], domain=OPTIMIZER_DOMAIN, y="total", xs=["x"]
        )
    )
    graph.output.append(helper.make_tensor_value_info("slope", TensorProto.FLOAT, [3]))
    for info in (*graph.input, *graph.output):
        info.type.tensor_type.elem_type = TensorProto.FLOAT
    compiled = compile_onnx(model, tmp_path).load()
    for values in ([1.5, 3.75, 4], [-0.5, 2, 0.5]):
        x = np.array(values, np.float32)
        result = compiled.run({"x": x})
        np.testing.assert_array_equal(result["slope"], weight)
        np.testing.assert_array_equal(result["d_x"], 2 * (x @ weight) * weight)
        np.testing.assert_array_equal(result["d_w"], 2 * (x @ weight) * x)


def test_runtime_axes_and_dynamic_extents_are_rejected() -> None:
    runtime = _model(
        {"x": (1, 1)},
        [
            helper.make_node("ReduceSum", ["x", "axes"], ["sum"], keepdims=1),
            helper.make_node("ReduceMean", ["sum"], ["loss"], keepdims=0),
        ],
        ["x"],
    )
    runtime.graph.input.append(
        helper.make_tensor_value_info("axes", TensorProto.INT64, (1,))
    )
    with pytest.raises(CompileError):
        load_model(runtime)
    for dimension in (0, "n"):
        model = _model(
            {"x": (1,)},
            [helper.make_node("ReduceSum", ["x"], ["loss"], keepdims=0)],
            ["x"],
        )
        for info in (model.graph.input[0], model.graph.output[1]):
            dim = info.type.tensor_type.shape.dim[0]
            if isinstance(dimension, int):
                dim.dim_value = dimension
            else:
                dim.dim_param = dimension
        with pytest.raises(CompileError):
            load_model(model)


def test_gradient_expansion_is_bounded() -> None:
    model = _model({"x": ()}, [helper.make_node("Neg", ["x"], ["loss"])], ["x"])
    for i in range(32):
        model.graph.node.append(
            helper.make_node(
                "Gradient",
                ["x"],
                [f"also_{i}"],
                xs=["x"],
                y="loss",
                domain=OPTIMIZER_DOMAIN,
            )
        )
    with pytest.raises(CompileError):
        load_model(model)
