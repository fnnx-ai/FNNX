from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError
from fnnx.extras.compilers.c.onnx.loader import (
    OPTIMIZER_DOMAIN,
    SUPPORTED_DOMAINS,
    load_model,
    resolve_opsets,
)

_Spec = tuple[int, tuple[int, ...]]
_VALUES: dict[str, dict[str, float | str]] = {
    "Momentum": {
        "alpha": 0.67,
        "beta": 0.21,
        "mode": "standard",
        "norm_coefficient": 0.013,
    },
    "Adagrad": {"epsilon": 0.02, "decay_factor": 0.005, "norm_coefficient": 0.03},
    "Adam": {
        "alpha": 0.37,
        "beta": 0.93,
        "epsilon": 0.007,
        "norm_coefficient": 0.011,
        "norm_coefficient_post": 0.005,
    },
}
_GROUPS: tuple[_Spec, ...] = (
    (TensorProto.FLOAT, (3, 5)),
    (TensorProto.DOUBLE, (2, 1, 4)),
    (TensorProto.FLOAT, ()),
    (TensorProto.DOUBLE, (2, 0)),
)


def _model(
    op: str,
    specs: tuple[_Spec, ...] = _GROUPS,
    *,
    nesterov: bool = False,
) -> ModelProto:
    inputs = [
        helper.make_tensor_value_info("rate", TensorProto.DOUBLE, []),
        helper.make_tensor_value_info("step", TensorProto.INT64, []),
    ]
    roles = {"Adam": "xgvh", "Adagrad": "xgh", "Momentum": "xgv"}[op]
    outputs = []
    for role in roles:
        for i, (dtype, shape) in enumerate(specs):
            inputs.append(helper.make_tensor_value_info(f"{role}{i}", dtype, shape))
            if role != "g":
                outputs.append(helper.make_empty_tensor_value_info(f"next_{role}{i}"))
    node = helper.make_node(
        op,
        [t.name for t in inputs],
        [t.name for t in outputs],
        domain=OPTIMIZER_DOMAIN,
    )
    attrs = _VALUES[op].copy()
    if nesterov:
        attrs["mode"] = "nesterov"
    node.attribute.extend(helper.make_attribute(k, v) for k, v in attrs.items())
    return helper.make_model(
        helper.make_graph([node], "step_model", inputs, outputs),
        opset_imports=[helper.make_opsetid(OPTIMIZER_DOMAIN, 1)],
    )


def _feeds(model: ModelProto) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(1284)
    feed = {"rate": np.array(0.0625), "step": np.array(0, dtype=np.int64)}
    for entry in model.graph.input[2:]:
        tensor = entry.type.tensor_type
        dtype = helper.tensor_dtype_to_np_dtype(tensor.elem_type)
        shape = tuple(dim.dim_value for dim in tensor.shape.dim)
        low = 0.25 if entry.name.startswith("h") else -1.0
        feed[entry.name] = rng.uniform(low, 1.0, size=shape).astype(dtype)
    return feed


@pytest.mark.parametrize(
    ("op", "nesterov"),
    [("Adam", False), ("Adagrad", False), ("Momentum", False), ("Momentum", True)],
)
def test_independent_heterogeneous_parameter_groups(
    tmp_path: Path, op: str, nesterov: bool
) -> None:
    model = _model(op, nesterov=nesterov)
    result = compile_onnx(model, tmp_path)
    assert result.report["memory"]["static_bytes"] == 0
    compiled = result.load()
    data = _feeds(model)
    with pytest.raises(HarnessError, match="status 1"):
        compiled.run({**data, "step": np.array(-1, dtype=np.int64)})
    for iteration in (0, 1, 53):
        data["step"] = np.array(iteration, dtype=np.int64)
        before = {name: arr.copy() for name, arr in data.items()}
        outputs = compiled.run(data)
        for key, array in before.items():
            np.testing.assert_array_equal(data[key], array)
        # Compare each group independently: ONNX 1.22 multi-parameter Adam
        # forces all results to float32 even for double-precision histories.
        for index, spec in enumerate(_GROUPS):
            one = _model(op, (spec,), nesterov=nesterov)
            feeds = {
                entry.name: data[entry.name if i < 2 else entry.name[:-1] + str(index)]
                for i, entry in enumerate(one.graph.input)
            }
            expected = ReferenceEvaluator(one).run(None, feeds)
            assert isinstance(expected, list)
            for entry, reference in zip(one.graph.output, expected, strict=True):
                key = entry.name[:-1] + str(index)
                dtype = helper.tensor_dtype_to_np_dtype(spec[0])
                assert outputs[key].dtype == dtype
                assert outputs[key].shape == spec[1]
                np.testing.assert_allclose(
                    outputs[key], reference, rtol=2e-6, atol=1e-7
                )
                data[key.removeprefix("next_")] = outputs[key]


@pytest.mark.parametrize("op", ["Adagrad", "Momentum", "Adam"])
def test_fixed_state_still_uses_the_checked_kernel(tmp_path: Path, op: str) -> None:
    model = _model(op, ((TensorProto.DOUBLE, (2, 4)),))
    feeds = _feeds(model)
    feeds["step"] = np.array(6, dtype=np.int64)
    expected = ReferenceEvaluator(model).run(None, feeds)
    assert isinstance(expected, list)
    model.graph.initializer.extend(
        numpy_helper.from_array(v, k) for k, v in feeds.items()
    )
    result = compile_onnx(model, tmp_path)
    assert len(result.report["kernels"]) == 1
    outputs = result.load().run({})
    for entry, reference in zip(model.graph.output, expected, strict=True):
        np.testing.assert_allclose(
            outputs[entry.name], reference, rtol=1e-12, atol=1e-14
        )


@pytest.mark.parametrize(
    "change",
    [
        "op",
        "overload",
        "version",
        "no_import",
        "local",
        "training_info",
        "missing_input",
        "empty_output",
        "missing_output",
        "mixed_domain",
    ],
)
def test_reject_unsupported_preview_models(change: str) -> None:
    model = _model("Momentum")
    node = model.graph.node[0]
    assert OPTIMIZER_DOMAIN not in SUPPORTED_DOMAINS
    if change == "op":
        node.op_type = "Gradient"
    elif change == "overload":
        node.overload = "local"
    elif change == "version":
        model.opset_import[0].version = 2
    elif change == "no_import":
        del model.opset_import[:]
    elif change == "local":
        model.functions.add(name="Momentum", domain=OPTIMIZER_DOMAIN)
    elif change == "training_info":
        model.training_info.add()
    elif change == "missing_input":
        del node.input[-1]
    elif change == "empty_output":
        node.output[0] = ""
    elif change == "missing_output":
        del node.output[-1]
    else:
        model.graph.node.append(
            helper.make_node("Gradient", [], ["bad"], domain=OPTIMIZER_DOMAIN)
        )
    with pytest.raises(CompileError):
        load_model(model)
    with pytest.raises(CompileError):
        resolve_opsets(model)


@pytest.mark.parametrize(
    "change",
    [
        "shape",
        "dtype",
        "step_rank",
        "rate_rank",
        "unknown",
        "duplicate",
        "bad_type",
        "missing",
        "mode",
        "epsilon",
        "coefficient",
    ],
)
def test_invalid_parameters_are_not_accepted(tmp_path: Path, change: str) -> None:
    model = _model("Adam" if change in {"epsilon", "coefficient"} else "Momentum")
    node = model.graph.node[0]
    attrs = {a.name: a for a in node.attribute}
    if change == "shape":
        model.graph.input[6].type.tensor_type.shape.dim[0].dim_value = 4
    elif change == "dtype":
        model.graph.input[6].type.tensor_type.elem_type = TensorProto.DOUBLE
    elif change in ("step_rank", "rate_rank"):
        model.graph.input[int(change == "step_rank")].type.tensor_type.shape.dim.add(
            dim_value=1
        )
    elif change == "unknown":
        node.attribute.append(helper.make_attribute("other", 0.4))
    elif change == "duplicate":
        node.attribute.append(attrs["alpha"])
    elif change == "bad_type":
        attrs["beta"].CopyFrom(helper.make_attribute("beta", 3))
    elif change == "missing":
        del node.attribute[0]
    elif change == "mode":
        attrs["mode"].s = b"unrecognized"
    elif change == "epsilon":
        attrs["epsilon"].f = 0.0
    else:
        attrs["alpha"].f = 1.0
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_mixed_standard_graph_and_runtime_extents(tmp_path: Path) -> None:
    model = _model("Adagrad", ((TensorProto.DOUBLE, (3, 4)),))
    model.opset_import.append(helper.make_opsetid("", 18))
    model.graph.node.append(helper.make_node("Add", ["next_x0", "next_h0"], ["sum"]))
    model.graph.output[0].CopyFrom(helper.make_empty_tensor_value_info("sum"))
    for entry in model.graph.input[2:]:
        entry.type.tensor_type.shape.dim[0].dim_param = "rows"
    compiled = compile_onnx(model, tmp_path, runtime_dims={"rows": 6}).load()
    reference = ReferenceEvaluator(model)
    for count in (1, 6, 3):
        data = _feeds(_model("Adagrad", ((TensorProto.DOUBLE, (count, 4)),)))
        data["step"] = np.asarray(count, dtype=np.int64)
        outputs = compiled.run(data)
        expected = reference.run(None, data)
        assert isinstance(expected, list)
        np.testing.assert_allclose(outputs["sum"], expected[0], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(
            outputs["next_h0"], expected[1], rtol=1e-12, atol=1e-14
        )


def test_optimizer_domain_does_not_authorize_nested_preview_ops() -> None:
    model = _model("Momentum")
    model.opset_import.append(helper.make_opsetid("", 18))
    branch = helper.make_graph(
        [helper.make_node("Gradient", [], ["bad"], domain=OPTIMIZER_DOMAIN)],
        "branch",
        [],
        [helper.make_tensor_value_info("bad", TensorProto.FLOAT, [])],
    )
    model.graph.node.append(
        helper.make_node(
            "If", ["condition"], ["out"], then_branch=branch, else_branch=branch
        )
    )
    with pytest.raises(CompileError, match="Nested"):
        load_model(model)
