from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import TensorProto, helper

from fnnx.extras.compilers.c import compile_onnx


@pytest.mark.parametrize("size", [0, 7])
def test_plain_tensor_is_always_present(tmp_path: Path, size: int) -> None:
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Neg", ["x"], ["t"]),
                helper.make_node("OptionalGetElement", ["t"], ["y"]),
                helper.make_node("OptionalHasElement", ["t"], ["present"]),
            ],
            "present_tensor",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [size])],
            [
                helper.make_tensor_value_info("y", TensorProto.FLOAT, [size]),
                helper.make_tensor_value_info("present", TensorProto.BOOL, []),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    x = np.arange(size, dtype=np.float32)
    result = compile_onnx(model, tmp_path).load().run(x=x)
    np.testing.assert_array_equal(result["y"], -x)
    assert result["present"].item() is True


@pytest.mark.parametrize("inputs", [[], [""]])
def test_omitted_optional_is_absent(tmp_path: Path, inputs: list[str]) -> None:
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("OptionalHasElement", inputs, ["present"])],
            "omitted",
            [],
            [helper.make_tensor_value_info("present", TensorProto.BOOL, [])],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )
    assert compile_onnx(model, tmp_path).load().run()["present"].item() is False
