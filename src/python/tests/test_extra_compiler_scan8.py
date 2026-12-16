from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError


def _scan(batch: int, length: int, directions: list[int]) -> ModelProto:
    tensor = helper.make_tensor_value_info
    dtype = TensorProto.FLOAT
    body = helper.make_graph(
        [
            helper.make_node("Sub", ["a", "b"], ["diff"]),
            helper.make_node("Add", ["s", "diff"], ["next"]),
            helper.make_node("Mul", ["next", "scale"], ["item"]),
        ],
        "difference",
        [tensor(n, dtype, [2]) for n in ("s", "a", "b")],
        [tensor(n, dtype, [2]) for n in ("next", "item")],
    )
    scan = helper.make_node(
        "Scan",
        ["", "init", "x", "y"],
        ["final", "trajectory"],
        body=body,
        num_scan_inputs=2,
        directions=directions,
    )
    return helper.make_model(
        helper.make_graph(
            [scan],
            "batched",
            [
                tensor("init", dtype, [batch, 2]),
                tensor("x", dtype, [batch, length, 2]),
                tensor("y", dtype, [batch, length, 2]),
                tensor("scale", dtype, [2]),
            ],
            [
                tensor("final", dtype, [batch, 2]),
                tensor("trajectory", dtype, [batch, length, 2]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 8)],
        ir_version=3,
    )


@pytest.mark.parametrize("batch,length", [(3, 1), (2, 5), (4, 3)])
@pytest.mark.parametrize("directions", [[0, 1], [1, 0], [1, 1]])
def test_scan8_isolates_batches_and_reads_captures(
    tmp_path: Path, batch: int, length: int, directions: list[int]
) -> None:
    native = compile_onnx(_scan(batch, length, directions), tmp_path).load()
    rng = np.random.default_rng(42)
    init = rng.integers(-5, 5, (batch, 2)).astype(np.float32)
    scale = np.array([-2, 3], dtype=np.float32)
    x, y = rng.integers(-5, 5, (2, batch, length, 2)).astype(np.float32)
    result = native.run({"init": init, "x": x, "y": y, "scale": scale})
    a = x[:, ::-1] if directions[0] else x
    b = y[:, ::-1] if directions[1] else y
    values = init[:, None, :] + np.cumsum(a - b, axis=1)
    np.testing.assert_array_equal(result["final"], values[:, -1])
    np.testing.assert_array_equal(result["trajectory"], values * scale)


@pytest.mark.parametrize("batch,length", [(0, 2), (2, 0), (200, 2)])
def test_scan8_rejects_empty_or_oversized_expansions(
    tmp_path: Path, batch: int, length: int
) -> None:
    with pytest.raises(CompileError, match="Scan"):
        compile_onnx(_scan(batch, length, [0, 0]), tmp_path)


def test_scan8_rejects_variable_sequence_lengths(tmp_path: Path) -> None:
    model = _scan(3, 4, [0, 0])
    model.graph.input.append(
        helper.make_tensor_value_info("lengths", TensorProto.INT64, [3])
    )
    model.graph.node[0].input[0] = "lengths"
    with pytest.raises(CompileError, match="Scan"):
        compile_onnx(model, tmp_path)


def test_scan8_rejects_mismatched_batch_sizes(tmp_path: Path) -> None:
    model = _scan(3, 4, [0, 1])
    model.graph.input[1].type.tensor_type.shape.dim[0].dim_value = 2
    with pytest.raises(CompileError, match="Scan"):
        compile_onnx(model, tmp_path)
