from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("onnx")

import onnx

from onnx import ModelProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.loader import SUPPORTED_DOMAINS, load_model


DOMAIN = "ai.onnx.preview"


def _attention() -> ModelProto:
    tensor = helper.make_tensor_value_info
    dtype = TensorProto.FLOAT
    shape = [1, 2, 2, 3]
    modifier = helper.make_graph(
        [helper.make_node("Mul", ["scores", "alpha"], ["scaled"])],
        "scale",
        [tensor("scores", dtype, shape)],
        [tensor("scaled", dtype, shape)],
        [numpy_helper.from_array(np.array(-1.5, dtype=np.float32), "alpha")],
    )
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "FlexAttention",
                    ["q", "k", "v"],
                    ["values"],
                    domain=DOMAIN,
                    score_mod=modifier,
                    scale=0.25,
                ),
                helper.make_node("Neg", ["values"], ["y"]),
            ],
            "preview_attention",
            [
                tensor("q", dtype, [1, 2, 2, 4]),
                tensor("k", dtype, [1, 2, 3, 4]),
                tensor("v", dtype, [1, 2, 3, 5]),
            ],
            [tensor("y", dtype, [1, 2, 2, 5])],
        ),
        opset_imports=[helper.make_opsetid("", 26), helper.make_opsetid(DOMAIN, 1)],
    )


@pytest.mark.skipif(
    not any(
        s.domain == DOMAIN and s.name == "FlexAttention"
        for s in onnx.defs.get_all_schemas_with_history()
    ),
    reason="Installed ONNX has no FlexAttention schema",
)
def test_schema_inlining_rechecks_domains_and_executes_modifier(tmp_path: Path) -> None:
    model = _attention()
    loaded = load_model(model)
    assert DOMAIN not in SUPPORTED_DOMAINS
    assert loaded.opsets == {"": 26}
    assert all(not n.domain for n in loaded.model.graph.node)
    assert model.graph.node[0].domain == DOMAIN
    rng = np.random.default_rng(42)
    q = rng.normal(size=(1, 2, 2, 4)).astype(np.float32)
    k = rng.normal(size=(1, 2, 3, 4)).astype(np.float32)
    v = rng.normal(size=(1, 2, 3, 5)).astype(np.float32)
    scores = (q @ k.swapaxes(-1, -2)) * (-0.375)
    exp = np.exp(scores - scores.max(axis=-1, keepdims=True))
    expected = -(exp / exp.sum(axis=-1, keepdims=True)) @ v
    native = compile_onnx(model, tmp_path).load()
    np.testing.assert_allclose(
        native.run(q=q, k=k, v=v)["y"], expected, rtol=1e-5, atol=1e-6
    )


def test_missing_schema_is_a_compile_error() -> None:
    with patch.object(
        onnx.defs, "get_schema", side_effect=RuntimeError("schema unavailable")
    ):
        with pytest.raises(CompileError, match="FlexAttention"):
            load_model(_attention())


@pytest.mark.parametrize("kind", ["op", "version", "override", "training", "modifier"])
def test_preview_does_not_enable_arbitrary_domains_or_local_overrides(
    kind: str,
) -> None:
    model = _attention()
    if kind == "op":
        model.graph.node[0].op_type = "Unknown"
    elif kind == "version":
        model.opset_import[1].version = 2
    elif kind == "override":
        fn = model.functions.add()
        fn.name = "FlexAttention"
        fn.domain = DOMAIN
    elif kind == "training":
        model.graph.node[0].domain = "ai.onnx.preview.training"
        model.opset_import[1].domain = "ai.onnx.preview.training"
    else:
        body = next(a.g for a in model.graph.node[0].attribute if a.HasField("g"))
        body.node[0].domain = "org.custom"
    with pytest.raises(CompileError):
        load_model(model)
