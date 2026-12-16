from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError


def _sample_history() -> ModelProto:
    tensor = helper.make_tensor_value_info
    row = TensorProto.FLOAT
    integer = TensorProto.INT64
    flag = TensorProto.BOOL
    body = helper.make_graph(
        [
            helper.make_node("Identity", ["active"], ["again"]),
            helper.make_node("Gather", ["values", "iteration"], ["sample"], axis=0),
        ],
        "fetch",
        [tensor("iteration", integer, []), tensor("active", flag, [])],
        [tensor("again", flag, []), tensor("sample", row, [3])],
    )
    loop = helper.make_node("Loop", ["count", "enabled"], ["history"], body=body)
    return helper.make_model(
        helper.make_graph(
            [loop],
            "record",
            [
                tensor("count", integer, []),
                tensor("enabled", flag, []),
                tensor("values", row, ["time", 3]),
            ],
            [tensor("history", row, ["time", 3])],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


@pytest.mark.parametrize("runtime", [False, True])
def test_loop_checks_explicit_scan_length_before_rows_and_at_exit(
    tmp_path: Path, runtime: bool
) -> None:
    model = _sample_history()
    artifact = (
        compile_onnx(model, tmp_path, runtime_dims={"time": 8})
        if runtime
        else compile_onnx(model, tmp_path, dim_bindings={"time": 8})
    )
    output = artifact.report["entrypoint"]["outputs"][0]
    assert output["shape"] == [8, 3]
    assert "length_parameter" not in output
    native = artifact.load()
    for steps in (8, 2, 1, 5, 6, 8) if runtime else (8,):
        values = np.arange(steps * 3, dtype=np.float32).reshape(steps, 3)
        for count, active in ((steps + 1, True), (steps - 1, True), (steps, False)):
            with pytest.raises(HarnessError, match="status 1"):
                native.run(
                    count=np.array(count, np.int64),
                    enabled=np.array(active),
                    values=values,
                )
        result = native.run(
            count=np.array(steps, np.int64), enabled=np.array(True), values=values
        )
        np.testing.assert_array_equal(result["history"], values)


def test_loop_unbound_symbol_is_not_assumed_to_be_one(tmp_path: Path) -> None:
    with pytest.raises(CompileError, match="Loop"):
        compile_onnx(_sample_history(), tmp_path)
