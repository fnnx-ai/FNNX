"""Exercise native kernels at each model import, independently of schema revision."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

import test_extra_compiler_differential as sweep
from onnx import TensorProto, defs, helper
from test_extra_compiler_early_numeric import check_group_scale_layout
from test_extra_compiler_opsets_early import check_early
from test_extra_compiler_legacy_label import _encoder

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.onnx.kernels import KERNELS
from fnnx.extras.compilers.c.onnx.loader import ML_DOMAIN

pytestmark = sweep.pytestmark

STANDARD_OPSETS = range(1, defs.onnx_opset_version() + 1)
ML_OPSETS = range(1, 6)


def test_native_kernel_coverage() -> None:
    # A missing registration must not silently turn a numerical check into a
    # successful rejection or remove it from parametrization altogether.
    for domain, minimums in (
        (
            "",
            enumerate(
                (
                    86,
                    86,
                    86,
                    86,
                    86,
                    86,
                    92,
                    93,
                    111,
                    125,
                    136,
                    141,
                    141,
                    142,
                    142,
                    143,
                    147,
                    153,
                    154,
                    160,
                    160,
                    160,
                    163,
                    164,
                    164,
                    166,
                    167,
                    167,
                ),
                start=1,
            ),
        ),
        (ML_DOMAIN, enumerate((14, 14, 14, 14, 15), start=1)),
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
    if name == "Resize" and opset == 10:
        variant = sweep.Variant(
            "asymmetric",
            ((1, 1, 4, 5), (4,)),
            {"mode": "nearest"},
            values={1: (1.0, 1.0, 0.6, 2.5)},
        )
        return sweep.Case(domain, name, opset, TensorProto.FLOAT, spec.kind, variant)
    for dtype in sweep._swept_element_types(schema, spec):
        for variant in spec.variants:
            if not sweep._variant_applies(schema, schema.since_version, dtype, variant):
                continue
            if not variant.attributes.keys() <= schema.attributes.keys():
                continue
            # The two oracles disagree on negative binary tree weights.
            if name == "TreeEnsembleClassifier" and variant.label != "binary_pair":
                continue
            return sweep.Case(domain, name, opset, dtype, spec.kind, variant)
    pytest.fail(f"No numerical case for {domain}.{name} at opset {opset}")


def _check_legacy_labels(opset: int, tmp_path: Path) -> None:
    if opset == 1:
        x = np.array([["cat", "unknown"], ["dog", "cat"]], dtype=object)
        model = _encoder(
            opset,
            TensorProto.STRING,
            x.shape,
            classes_strings=["cat", "dog"],
            default_int64=-5,
        )
        expected = np.array([[0, -5], [1, 0]], dtype=np.int64)
    else:
        x = np.array([[0, 1, 7, -1]], dtype=np.int64)
        model = _encoder(
            opset,
            TensorProto.INT64,
            x.shape,
            keys_int64s=[0, 1, -1],
            values_floats=[1.5, -2.5, 0.0],
            default_float=-0.5,
        )
        expected = np.array([[1.5, -2.5, -0.5, 0]], dtype=np.float32)
    actual = compile_onnx(model, tmp_path).load().run(x=x)["y"]
    np.testing.assert_array_equal(actual, expected, strict=True)


def _check_with_runtime(case: sweep.Case, revision: int, tmp_path: Path) -> None:
    model = sweep._model(case)
    feeds = sweep._feeds(case)
    if case.op_type in {
        "TopK",
        "Unique",
        "Celu",
        "Elu",
        "Selu",
        "Hardmax",
        "ReduceMin",
        "ReduceMax",
        "Where",
    }:
        # Keep NaN ordering and signed zero out of comparisons between runtimes.
        operand = "in1" if case.op_type == "Where" else "in0"
        x = feeds[operand]
        size = x.size // 2 if case.op_type == "Unique" else x.size
        values = np.linspace(-2, 2, size, dtype=x.dtype)
        feeds[operand] = (
            np.random.default_rng(sweep.SEED)
            .permutation(np.resize(values, x.size))
            .reshape(x.shape)
        )

    # Runtime can lag the installed ONNX package. Give it the same single-node
    # schema near its first release, leaving the C input unchanged.
    oracle = deepcopy(model)
    if case.domain == ML_DOMAIN:
        oracle.opset_import.append(helper.make_opsetid("", 20))
    else:
        oracle.opset_import[0].version = min(case.version, max(7, revision))
        assert (
            defs.get_schema(case.op_type, oracle.opset_import[0].version).since_version
            == revision
        )
    oracle.ir_version = helper.find_min_ir_version_for(
        oracle.opset_import, ignore_unknown=True
    )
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
    if not domain and check_early(name, opset, tmp_path):
        return
    if name == "GroupNormalization" and opset < 21:
        check_group_scale_layout(tmp_path, opset)
        return
    if domain == ML_DOMAIN and name == "LabelEncoder" and opset < 4:
        _check_legacy_labels(opset, tmp_path)
        return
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
