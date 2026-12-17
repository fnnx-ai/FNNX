import ctypes
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx
from fnnx.extras.compilers.c.errors import CompileError, HarnessError
from fnnx.extras.compilers.c.sequence_view import SequencePart, SequenceView, TensorView


def _model(
    op: str,
    *,
    optional: bool = False,
    item_shape: list[int | None] | None = None,
    position: int | None = None,
    tensor_shape: tuple[int, ...] = (2, 3),
) -> ModelProto:
    dtype = TensorProto.INT32
    item = helper.make_tensor_type_proto(dtype, item_shape)
    seq = helper.make_sequence_type_proto(item)
    opt = helper.make_optional_type_proto(seq)
    inputs = [helper.make_value_info("items", opt if optional else seq)]
    if op == "SequenceInsert":
        inputs.append(helper.make_tensor_value_info("value", dtype, tensor_shape))
        if position is not None:
            inputs.append(helper.make_tensor_value_info("offset", position, []))
    result = helper.make_value_info(
        "output", opt if optional and op == "Identity" else seq
    )
    return helper.make_model(
        helper.make_graph(
            [helper.make_node(op, [v.name for v in inputs], ["output"])],
            "borrow",
            inputs,
            [result],
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


def _check(actual: list[np.ndarray], expected: list[np.ndarray]) -> None:
    for item, source in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(item, source)
        assert not np.shares_memory(item, source)


@pytest.mark.parametrize("op", ["Identity", "OptionalGetElement"])
@pytest.mark.parametrize("optional", [True, False])
def test_dynamic_rank_identity_and_optional_extraction(
    tmp_path: Path, op: str, optional: bool
) -> None:
    result = compile_onnx(_model(op, optional=optional), tmp_path)
    assert result.report["entrypoint"]["outputs"][0]["sequence_parts"] == 1
    assert result.report["memory"]["static_bytes"] == 0
    native = result.load()
    if optional:
        if op == "Identity":
            assert native.run()["output"] is None
            assert native.run(items=None)["output"] is None
        else:
            with pytest.raises(HarnessError, match="status 1"):
                native.run()
    else:
        with pytest.raises(HarnessError, match="missing"):
            native.run()
    x = np.arange(12, dtype=np.int32).reshape(3, 4)
    for values in ([], [x.T, np.array(4, dtype=np.int32), x[:0]], [x[:, ::2]] * 25):
        _check(native.run(items=values)["output"], values)


def test_runtime_item_contracts_apply_to_all_items(tmp_path: Path) -> None:
    native = compile_onnx(_model("Identity", item_shape=[None, 3]), tmp_path).load()
    x = np.ones((4, 3), dtype=np.int32)
    _check(native.run(items=[x, x[:0], x[1:]])["output"], [x, x[:0], x[1:]])
    for wrong in (x.T, x[0], x.reshape(2, 2, 3)):
        with pytest.raises(HarnessError, match="status 1"):
            native.run(items=[x, wrong])
    with pytest.raises(HarnessError, match="dtype"):
        native.run(items=[x, x.astype(np.int64)])
    with pytest.raises(HarnessError, match="sequence"):
        native.run(items=x)


@pytest.mark.parametrize("dtype", [TensorProto.INT32, TensorProto.INT64])
def test_sequence_insert_borrows_two_slices_and_one_tensor(
    tmp_path: Path, dtype: int
) -> None:
    index_type = np.int32 if dtype == TensorProto.INT32 else np.int64
    artifact = compile_onnx(_model("SequenceInsert", position=dtype), tmp_path)
    assert artifact.report["entrypoint"]["outputs"][0]["sequence_parts"] == 3
    assert artifact.report["memory"]["weights_bytes"] == 16
    native = artifact.load()
    x = np.arange(6, dtype=np.int32).reshape(2, 3)
    for seq in ([], [x.T, x[:0], x[0]], [x] * 17):
        n = len(seq)
        for i in (-n, 0, n // 2, n):
            expected = seq.copy()
            expected.insert(i, x)
            _check(
                native.run(items=seq, value=x, offset=index_type(i))["output"], expected
            )
        for i in (-n - 1, n + 1, np.iinfo(index_type).min, np.iinfo(index_type).max):
            with pytest.raises(HarnessError, match="status 1"):
                native.run(items=seq, value=x, offset=index_type(i))


@pytest.mark.parametrize("shape", [(), (0,), (3, 1)])
def test_append_static_tensor_with_stable_storage(
    tmp_path: Path, shape: tuple[int, ...]
) -> None:
    model = _model("SequenceInsert", tensor_shape=shape)
    x = np.ones(shape, dtype=np.int32)
    model.graph.initializer.append(numpy_helper.from_array(x, "value"))
    native = compile_onnx(model, tmp_path).load()
    _check(native.run(items=[])["output"], [x])


def test_sequence_cannot_borrow_a_reusable_intermediate(tmp_path: Path) -> None:
    model = _model("SequenceInsert")
    model.graph.node[0].input[1] = "computed"
    model.graph.node.insert(0, helper.make_node("Neg", ["value"], ["computed"]))
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


def test_malformed_descriptors_return_status_before_read(tmp_path: Path) -> None:
    artifact = compile_onnx(_model("Identity"), tmp_path)
    native = artifact.load()
    call = getattr(native._library, artifact.report["entrypoint"]["symbol"])
    output = SequencePart()
    destination = ctypes.byref(output)
    workspace = native.allocate_workspace()
    assert call(None, destination, workspace) == 1
    assert call(ctypes.byref(SequenceView(None, 1)), destination, workspace) == 1
    assert call(ctypes.byref(SequenceView(None, 0)), destination, workspace) == 0
    data = ctypes.c_int32(1)
    item = TensorView(ctypes.addressof(data), None, 1)
    view = SequenceView(ctypes.addressof(item), 1)
    assert call(ctypes.byref(view), destination, workspace) == 1
    for extent in (-1, 2**63 - 1):
        dim = ctypes.c_int64(extent)
        item.shape = ctypes.addressof(dim)
        assert call(ctypes.byref(view), destination, workspace) == 1
    dim = ctypes.c_int64(1)
    item.shape = ctypes.addressof(dim)
    item.data = None
    assert call(ctypes.byref(view), destination, workspace) == 1
    dim.value = 0
    assert call(ctypes.byref(view), destination, workspace) == 0


@pytest.mark.parametrize("optional,version", [(True, 15), (True, 18), (False, 18)])
def test_sequence_presence_is_not_sequence_length(
    tmp_path: Path, optional: bool, version: int
) -> None:
    model = _model("OptionalHasElement", optional=optional, item_shape=[None])
    model.opset_import[0].version = version
    model.graph.output[0].CopyFrom(
        helper.make_tensor_value_info("output", TensorProto.BOOL, ())
    )
    compiled = compile_onnx(model, tmp_path).load()
    if optional:
        assert compiled.run()["output"].item() is False
        assert compiled.run(items=None)["output"].item() is False
    else:
        with pytest.raises(HarnessError):
            compiled.run()
        model.opset_import[0].version = 17
        with pytest.raises(CompileError):
            compile_onnx(model, tmp_path / "legacy")
    for items in ([], [np.empty(0, np.int32)], [np.ones(2, np.int32)]):
        assert compiled.run(items=items)["output"].item() is True
    with pytest.raises(HarnessError):
        compiled.run(items=[np.ones(2, np.float32)])
    with pytest.raises(HarnessError):
        compiled.run(items=[np.ones((2, 1), np.int32)])
