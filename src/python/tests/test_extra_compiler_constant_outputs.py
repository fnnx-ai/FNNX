from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError


def _constant_nonzero(shape: list[int | None]) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("NonZero", ["x"], ["y"])],
            "fixed_indices",
            [],
            [helper.make_tensor_value_info("y", TensorProto.INT64, shape)],
            [numpy_helper.from_array(np.array([[0, 1], [9, 0]], dtype=np.int32), "x")],
        ),
        opset_imports=[helper.make_opsetid("", 24)],
    )


def test_folded_output_replaces_inferred_symbolic_extents(tmp_path: Path) -> None:
    artifact = compile_onnx(_constant_nonzero([2, None]), tmp_path)
    assert artifact.report["entrypoint"]["outputs"][0]["shape"] == [2, 2]
    np.testing.assert_array_equal(artifact.load().run()["y"], [[0, 1], [1, 0]])


def test_folded_output_respects_fixed_declared_extents(tmp_path: Path) -> None:
    with pytest.raises(CompileError):
        compile_onnx(_constant_nonzero([2, 4]), tmp_path)
