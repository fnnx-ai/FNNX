"""Exercise native kernels at each model import, independently of schema revision."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

import test_extra_compiler_differential as sweep
from onnx import TensorProto, defs, helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.onnx.kernels import KERNELS
from fnnx.extras.compilers.c.onnx.loader import ML_DOMAIN

pytestmark = sweep.pytestmark

STANDARD_OPSETS = range(20, defs.onnx_opset_version() + 1)
ML_OPSETS = range(1, 6)


def test_native_kernel_coverage() -> None:
    # A missing registration must not silently turn a numerical check into a
    # successful rejection or remove it from parametrization altogether.
    for domain, minimums in (
        ("", enumerate((145, 147, 160, 163, 164, 164, 166, 167, 167), start=20)),
        (ML_DOMAIN, enumerate((13, 13, 13, 14, 15), start=1)),
    ):
        for opset, minimum in minimums:
            if not domain and opset not in STANDARD_OPSETS:
                continue
            supported = [
                name
                for registered, name in KERNELS.registered_ops()
                if registered == domain and KERNELS.select(domain, name, opset)
            ]
            assert len(supported) >= minimum, (domain, opset, supported)


def _representative(schema: defs.OpSchema, opset: int) -> sweep.Case:
    domain, name = schema.domain, schema.name
    spec = sweep.SWEEP[domain, name]
    for dtype in sweep._swept_element_types(schema, spec):
        for variant in spec.variants:
            if not sweep._variant_applies(schema, schema.since_version, dtype, variant):
                continue
            # The two oracles disagree on negative binary tree weights.
            if name == "TreeEnsembleClassifier" and variant.label != "binary_pair":
                continue
            return sweep.Case(domain, name, opset, dtype, spec.kind, variant)
    pytest.fail(f"No numerical case for {domain}.{name} at opset {opset}")


def _check_with_runtime(case: sweep.Case, revision: int, tmp_path: Path) -> None:
    model = sweep._model(case)
    feeds = sweep._feeds(case)
    if case.op_type in {"TopK", "Unique", "Celu", "Elu", "Selu"}:
        # Keep NaN ordering and signed zero out of comparisons between runtimes.
        x = feeds["in0"]
        size = x.size // 2 if case.op_type == "Unique" else x.size
        values = np.linspace(-2, 2, size, dtype=x.dtype)
        feeds["in0"] = (
            np.random.default_rng(sweep.SEED)
            .permutation(np.resize(values, x.size))
            .reshape(x.shape)
        )

    # Runtime can lag the installed ONNX package. Give it the same single-node
    # schema at the earliest import in our range, leaving the C input unchanged.
    oracle = deepcopy(model)
    if case.domain == ML_DOMAIN:
        oracle.opset_import.append(helper.make_opsetid("", 20))
    else:
        oracle.opset_import[0].version = max(20, revision)
    oracle.ir_version = helper.find_min_ir_version_for(oracle.opset_import)
    expected = sweep._onnxruntime_outputs(oracle, feeds)
    # Older ONNX shape inference only supplies the rank for these static outputs.
    if case.op_type in {"Einsum", "OneHot"} and defs.onnx_opset_version() < 27:
        model.graph.output[0].CopyFrom(
            helper.make_tensor_value_info("out0", case.elem_type, expected[0].shape)
        )
    outputs = compile_onnx(model, tmp_path).load().run(feeds)
    sweep._assert_matches(case, [outputs[o.name] for o in model.graph.output], expected)


@pytest.mark.parametrize(
    "domain,name,opset",
    [
        (domain, name, opset)
        for domain, name in KERNELS.registered_ops()
        if domain in ("", ML_DOMAIN)
        for opset in (ML_OPSETS if domain else STANDARD_OPSETS)
    ],
)
def test_kernel_at_model_opset(
    domain: str, name: str, opset: int, tmp_path: Path
) -> None:
    selected = KERNELS.select(domain, name, opset)
    try:
        schema = defs.get_schema(name, opset, domain)
    except defs.SchemaError:
        assert selected is None
        return
    if schema.since_version not in KERNELS.registered_versions(domain, name):
        assert selected is None
        return
    assert selected is not None
    assert selected.since_version == schema.since_version
    case = _representative(schema, opset)
    # Old evaluators require optional NMS operands or re2, or differ on
    # ordering and inverse-index shapes. Use Runtime for those cases too.
    legacy_oracle = defs.onnx_opset_version() < 27 and name in {
        "Einsum",
        "OneHot",
        "NonMaxSuppression",
        "RegexFullMatch",
        "TopK",
        "Unique",
    }
    if not legacy_oracle and sweep.evaluator_is_version_faithful(domain, name, opset):
        sweep._assert_matches(case, *sweep._execute(case, tmp_path))
    else:
        _check_with_runtime(case, schema.since_version, tmp_path)


@pytest.mark.parametrize("standard", STANDARD_OPSETS)
@pytest.mark.parametrize("ml", ML_OPSETS)
def test_mixed_domain_imports(standard: int, ml: int, tmp_path: Path) -> None:
    graph = helper.make_graph(
        [
            helper.make_node(
                "Scaler",
                ["x"],
                ["scaled"],
                domain=ML_DOMAIN,
                offset=[1.0, -2.0],
                scale=[2.0, 0.5],
            ),
            helper.make_node("Flatten", ["scaled"], ["y"], axis=0),
        ],
        "mixed",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", standard),
            helper.make_opsetid(ML_DOMAIN, ml),
        ],
    )
    x = np.array([[0, 4], [3, -4]], dtype=np.float32)
    result = compile_onnx(model, tmp_path).load().run({"x": x})
    np.testing.assert_array_equal(result["y"], [[-2, 3, 4, -1]])
