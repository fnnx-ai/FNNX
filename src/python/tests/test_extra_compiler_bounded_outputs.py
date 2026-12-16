from __future__ import annotations

from pathlib import Path

import pytest

from fnnx.extras.compilers.c.errors import CompileError, HarnessError

pytest.importorskip("onnx")
np = pytest.importorskip("numpy")

from fnnx.extras.compilers.c import compile_onnx  # noqa: E402
from onnx import ModelProto, NodeProto, TensorProto, ValueInfoProto, helper  # noqa: E402

_tensor = helper.make_tensor_value_info


def _model(
    nodes: list[NodeProto], inputs: list[ValueInfoProto], outputs: list[ValueInfoProto]
) -> ModelProto:
    return helper.make_model(
        helper.make_graph(nodes, "bounded", inputs, outputs),
        opset_imports=[helper.make_opsetid("", 21)],
    )


def test_nonzero_runtime_batch_and_count(tmp_path: Path) -> None:
    model = _model(
        [helper.make_node("NonZero", ["x"], ["y"])],
        [_tensor("x", TensorProto.FLOAT, ["batch", 3])],
        [_tensor("y", TensorProto.INT64, [2, "count"])],
    )
    artifact = compile_onnx(model, tmp_path, runtime_dims={"batch": 7})
    output = artifact.report["entrypoint"]["outputs"][0]
    assert output["shape"] == [2, 21]
    assert output["bytes"] == 2 * 21 * 8
    assert output["length_axis"] == 1
    header = artifact.header_path.read_text()
    assert f"size_t* {output['length_parameter']}" in header
    assert f"#define {output['macro']}_LENGTH_MAX 21" in header
    assert f"#define {output['macro']}_LENGTH_AXIS 1" in header
    compiled = artifact.load()
    for batch in (2, 7, 1, 5):
        x = np.arange(batch * 3, dtype=np.float32).reshape(batch, 3)
        for data in (x % 3, np.ones_like(x), np.zeros_like(x)):
            np.testing.assert_array_equal(
                compiled.run(x=data)["y"], np.asarray(np.nonzero(data))
            )


@pytest.mark.parametrize("shape", [[], [3, 0, 7]])
def test_zero_capacity_still_returns_length(tmp_path: Path, shape: list[int]) -> None:
    model = _model(
        [helper.make_node("NonZero", ["x"], ["y"])],
        [_tensor("x", TensorProto.INT32, shape)],
        [_tensor("y", TensorProto.INT64, [len(shape), None])],
    )
    artifact = compile_onnx(model, tmp_path)
    assert artifact.report["entrypoint"]["outputs"][0]["bytes"] == 0
    compiled = artifact.load()
    for value in (0, 1):
        x = np.full(shape, value, dtype=np.int32)
        assert compiled.run(x=x)["y"].shape == (len(shape), np.count_nonzero(x))


def test_lengths_have_distinct_parameters_and_results_are_packed(
    tmp_path: Path,
) -> None:
    model = _model(
        [
            helper.make_node("Compress", ["x", "mask"], ["y"], axis=-2),
            helper.make_node("NonZero", ["mask"], ["y_length"]),
        ],
        [
            _tensor("x", TensorProto.DOUBLE, [3, 5, 2]),
            _tensor("mask", TensorProto.BOOL, [4]),
        ],
        [
            _tensor("y", TensorProto.DOUBLE, [3, None, 2]),
            _tensor("y_length", TensorProto.INT64, [1, None]),
        ],
    )
    artifact = compile_onnx(model, tmp_path)
    outputs = artifact.report["entrypoint"]["outputs"]
    assert outputs[0]["shape"] == [3, 4, 2]
    assert (
        len(
            {
                spec[field]
                for spec in outputs
                for field in ("c_name", "length_parameter")
            }
        )
        == 4
    )
    compiled = artifact.load()
    x = np.arange(30, dtype=np.float64).reshape(3, 5, 2)
    for bits in range(16):
        mask = np.array([bits & (1 << bit) != 0 for bit in range(4)])
        outputs_by_name = compiled.run(x=x, mask=mask)
        np.testing.assert_array_equal(
            outputs_by_name["y"], np.compress(mask, x, axis=1)
        )
        np.testing.assert_array_equal(
            outputs_by_name["y_length"], np.asarray(np.nonzero(mask))
        )


def test_fixed_count_is_checked_before_writes(tmp_path: Path) -> None:
    model = _model(
        [helper.make_node("NonZero", ["x"], ["y"])],
        [_tensor("x", TensorProto.INT64, [6])],
        [_tensor("y", TensorProto.INT64, [1, 2])],
    )
    artifact = compile_onnx(model, tmp_path)
    assert "length_parameter" not in artifact.report["entrypoint"]["outputs"][0]
    compiled = artifact.load()
    for count in range(7):
        x = np.arange(6, dtype=np.int64) < count
        if count == 2:
            np.testing.assert_array_equal(
                compiled.run(x=x.astype(np.int64))["y"], [[0, 1]]
            )
        else:
            with pytest.raises(HarnessError, match="status 1"):
                compiled.run(x=x.astype(np.int64))


def test_impossible_count_rejected(tmp_path: Path) -> None:
    model = _model(
        [helper.make_node("NonZero", ["x"], ["y"])],
        [_tensor("x", TensorProto.INT64, [6])],
        [_tensor("y", TensorProto.INT64, [1, 7])],
    )
    with pytest.raises(CompileError, match="extent"):
        compile_onnx(model, tmp_path)
