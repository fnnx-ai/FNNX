from __future__ import annotations

from pathlib import Path

import pytest

from fnnx.extras.compilers.c.errors import CompileError, HarnessError

pytest.importorskip("onnx")
np = pytest.importorskip("numpy")

from fnnx.extras.compilers.c import compile_onnx  # noqa: E402
from onnx import ModelProto, NodeProto, TensorProto, ValueInfoProto, helper  # noqa: E402

from onnx.reference import ReferenceEvaluator  # noqa: E402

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


def _nms(center: int, n: int, count: int | None = None) -> ModelProto:
    inputs = [
        _tensor("boxes", TensorProto.FLOAT, [2, n, 4]),
        _tensor("scores", TensorProto.FLOAT, [2, 3, n]),
        _tensor("limit", TensorProto.INT64, [1]),
        _tensor("iou", TensorProto.FLOAT, [1]),
        _tensor("threshold", TensorProto.FLOAT, [1]),
    ]
    return _model(
        [
            helper.make_node(
                "NonMaxSuppression",
                [operand.name for operand in inputs],
                ["indices"],
                center_point_box=center,
            )
        ],
        inputs,
        [_tensor("indices", TensorProto.INT64, [count, 3])],
    )


@pytest.mark.parametrize(("center", "n"), [(0, 12), (1, 8), (0, 0)])
def test_nms_varied_limits_and_thresholds(tmp_path: Path, center: int, n: int) -> None:
    model = _nms(center, n)
    artifact = compile_onnx(model, tmp_path)
    assert artifact.report["entrypoint"]["outputs"][0]["shape"] == [6 * n, 3]
    compiled = artifact.load()
    reference = ReferenceEvaluator(model)
    rng = np.random.default_rng(7630)
    for limit, iou, threshold in (
        (0, 0.1, 0.0),
        (3, 0.5, 0.2),
        (36, 1, -0.5),
        (10, 0.2, 1),
    ):
        feeds = {
            "boxes": rng.random((2, n, 4), dtype=np.float32),
            "scores": rng.integers(0, 4, size=(2, 3, n)).astype(np.float32) / 4,
            "limit": np.array([limit], dtype=np.int64),
            "iou": np.array([iou], dtype=np.float32),
            "threshold": np.array([threshold], dtype=np.float32),
        }
        expected = reference.run(None, feeds)
        assert isinstance(expected, list)
        np.testing.assert_array_equal(compiled.run(feeds)["indices"], expected[0])


def test_nms_checked_output_and_threshold(tmp_path: Path) -> None:
    compiled = compile_onnx(_nms(0, 3, 6), tmp_path).load()
    feeds = {
        "boxes": np.zeros((2, 3, 4), dtype=np.float32),
        "scores": np.ones((2, 3, 3), dtype=np.float32),
        "limit": np.array([1], dtype=np.int64),
        "iou": np.array([0.3], dtype=np.float32),
        "threshold": np.array([0.2], dtype=np.float32),
    }
    assert compiled.run(feeds)["indices"].shape == (6, 3)
    for limit, iou in [(2, 0.3), (0, 0.3), (1, 1.1), (1, -0.1)]:
        feeds["limit"][0] = limit
        feeds["iou"][0] = iou
        with pytest.raises(HarnessError, match="status 1"):
            compiled.run(feeds)


def test_nms_static_limit_bounds_capacity(tmp_path: Path) -> None:
    model = _nms(0, 20)
    model.graph.initializer.append(
        helper.make_tensor("limit", TensorProto.INT64, [1], [3])
    )
    del model.graph.input[2]
    artifact = compile_onnx(model, tmp_path)
    assert artifact.report["entrypoint"]["outputs"][0]["shape"] == [18, 3]


@pytest.mark.parametrize("sorted_flag", [0, 1])
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_unique_slice_order_and_optional_outputs(
    tmp_path: Path, axis: int, sorted_flag: int
) -> None:
    shape = [4, 4, 4]
    outputs = ["y", "indices", "inverse", "counts"]
    model = _model(
        [helper.make_node("Unique", ["x"], outputs, axis=axis, sorted=sorted_flag)],
        [_tensor("x", TensorProto.INT32, shape)],
        [helper.make_empty_tensor_value_info(name) for name in outputs],
    )
    artifact = compile_onnx(model, tmp_path)
    assert [
        entry.get("length_axis") for entry in artifact.report["entrypoint"]["outputs"]
    ] == [axis % 3, 0, None, 0]
    compiled = artifact.load()
    x = np.arange(64, dtype=np.int32).reshape(shape)
    for slices in ([2, 0, 2, 3], [3, 3, 3, 3], [3, 2, 0, 1]):
        data = np.take(x, slices, axis=axis)
        result = compiled.run(x=data)
        y, indices, inverse, counts = np.unique(
            data, axis=axis, return_index=True, return_inverse=True, return_counts=True
        )
        order = np.arange(indices.size) if sorted_flag else np.argsort(indices)
        np.testing.assert_array_equal(result["y"], np.take(y, order, axis=axis))
        np.testing.assert_array_equal(result["indices"], indices[order])
        np.testing.assert_array_equal(result["counts"], counts[order])
        np.testing.assert_array_equal(
            result["inverse"], np.argsort(order)[inverse.reshape(-1)]
        )


def test_unique_omitted_outputs_and_mixed_lengths(tmp_path: Path) -> None:
    model = _model(
        [helper.make_node("Unique", ["x"], ["y", "", "", "counts"], sorted=0)],
        [_tensor("x", TensorProto.INT64, [6])],
        [
            _tensor("y", TensorProto.INT64, [None]),
            _tensor("counts", TensorProto.INT64, [2]),
        ],
    )
    compiled = compile_onnx(model, tmp_path).load()
    result = compiled.run(x=np.array([5, 5, 3, 3, 5, 5], dtype=np.int64))
    np.testing.assert_array_equal(result["y"], [5, 3])
    np.testing.assert_array_equal(result["counts"], [4, 2])
    with pytest.raises(HarnessError, match="status 1"):
        compiled.run(x=np.arange(6, dtype=np.int64))


def test_unique_rejects_conflicting_fixed_lengths(tmp_path: Path) -> None:
    model = _model(
        [helper.make_node("Unique", ["x"], ["y", "indices"])],
        [_tensor("x", TensorProto.INT64, [6])],
        [
            _tensor("y", TensorProto.INT64, [2]),
            _tensor("indices", TensorProto.INT64, [3]),
        ],
    )
    with pytest.raises(CompileError, match="conflicting Unique"):
        compile_onnx(model, tmp_path)
