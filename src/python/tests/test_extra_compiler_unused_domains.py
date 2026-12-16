from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError
from fnnx.extras.compilers.c.onnx.loader import load_model


def _export() -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("Neg", ["x"], ["y"])],
            "exported",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
        ),
        opset_imports=[
            helper.make_opsetid("", 18),
            helper.make_opsetid("org.source", 4),
            helper.make_opsetid("ai.onnx.ml", 2),
        ],
    )


def test_discard_only_unused_foreign_imports(tmp_path: Path) -> None:
    model = _export()
    loaded = load_model(model)
    assert loaded.opsets == {"": 18, "ai.onnx.ml": 2}
    assert [i.domain for i in loaded.model.opset_import] == ["", "ai.onnx.ml"]
    assert [i.domain for i in model.opset_import] == ["", "org.source", "ai.onnx.ml"]
    native = compile_onnx(model, tmp_path).load()
    result = native.run(x=np.array([1, -3], dtype=np.float32))
    np.testing.assert_array_equal(result["y"], [-1, 3])


@pytest.mark.parametrize(
    "scope",
    [
        "top",
        "subgraph",
        "graph_list",
        "local",
        "function_body",
        "default_graph",
        "training",
    ],
)
def test_used_foreign_domains_stay_unsupported(scope: str) -> None:
    model = _export()
    custom = helper.make_node("Custom", ["x"], ["z"], domain="org.source")
    nested = helper.make_graph([custom], "nested", [], [])
    if scope == "top":
        model.graph.node.append(custom)
    elif scope == "training":
        model.training_info.add().algorithm.CopyFrom(nested)
    elif scope in ("subgraph", "graph_list"):
        inner = helper.make_node("Wrapper", [], ["wrapped"], body=nested)
        body = helper.make_graph([inner], "inner", [], [])
        model.graph.node[0].attribute.append(
            helper.make_attribute("bodies", [body] if scope == "graph_list" else body)
        )
    else:
        fn = model.functions.add()
        fn.name = "Local"
        if scope == "local":
            fn.domain = "org.source"
        elif scope == "function_body":
            fn.node.append(custom)
        else:
            fn.attribute_proto.append(helper.make_attribute("body", nested))
    with pytest.raises(CompileError, match="org.source"):
        load_model(model)


@pytest.mark.parametrize("v", [0, 9])
def test_invalid_or_conflicting_unused_imports_still_rejected(v: int) -> None:
    model = _export()
    model.opset_import.append(helper.make_opsetid("org.source", v))
    with pytest.raises(CompileError, match="org.source"):
        load_model(model)
