from __future__ import annotations

from pathlib import Path

import pytest

from fnnx.extras.compilers.c.errors import CompileError, HarnessError

pytest.importorskip("onnx")
np = pytest.importorskip("numpy")

from fnnx.extras.compilers.c import compile_onnx  # noqa: E402
from fnnx.extras.compilers.c.onnx.frontend import prepare_model  # noqa: E402
from fnnx.extras.compilers.c.onnx.functions import function_model  # noqa: E402
from fnnx.extras.compilers.c.onnx.loader import load_model  # noqa: E402
from onnx import ModelProto, NodeProto, TensorProto, helper  # noqa: E402
from onnx.reference import ReferenceEvaluator  # noqa: E402

_tensor = helper.make_tensor_value_info


def _model(nodes: list[NodeProto], shape: list[int]) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "Split", ["sizes"], ["height", "free", "width"], num_outputs=3
                ),
                *nodes,
                helper.make_node("Equal", ["width", "three"], ["equal"]),
            ],
            "extent",
            [
                _tensor("sizes", TensorProto.INT64, [3]),
                _tensor("x", TensorProto.FLOAT, []),
            ],
            [
                _tensor("y", TensorProto.FLOAT, shape),
                _tensor("free", TensorProto.INT64, [1]),
                _tensor("equal", TensorProto.BOOL, [1]),
            ],
            initializer=[
                helper.make_tensor("one", TensorProto.INT64, [1], [1]),
                helper.make_tensor("three", TensorProto.INT64, [1], [3]),
                helper.make_tensor("zero", TensorProto.INT64, [1], [0]),
                helper.make_tensor("last", TensorProto.INT64, [1], [-1]),
                helper.make_tensor("reverse", TensorProto.INT64, [2], [2, 0]),
                helper.make_tensor("start", TensorProto.INT64, [], [0]),
                helper.make_tensor("step", TensorProto.INT64, [], [1]),
            ],
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )


def test_checked_dimensions_survive_reordering_and_spare_input_values(
    tmp_path: Path,
) -> None:
    model = _model(
        [
            helper.make_node("Gather", ["sizes", "reverse"], ["reordered"]),
            helper.make_node("ConstantOfShape", ["reordered"], ["zeros"]),
            helper.make_node("Add", ["x", "zeros"], ["filled"]),
            helper.make_node("Concat", ["height", "width"], ["target"], axis=0),
            helper.make_node("Reshape", ["filled", "target"], ["y"]),
        ],
        [5, 3],
    )
    prepared = prepare_model(load_model(model))
    assert prepared.input_checks == {"sizes": (None, None, 3)}
    compiled = compile_onnx(model, tmp_path).load()
    reference = ReferenceEvaluator(model)
    for extra in (-55, 0, 3, 500):
        feeds = {
            "sizes": np.array([5, extra, 3], dtype=np.int64),
            "x": np.array(extra, dtype=np.float32),
        }
        result = compiled.run(feeds)
        expected = reference.run(None, feeds)
        assert isinstance(expected, list)
        for key, tensor in zip(("y", "free", "equal"), expected, strict=True):
            np.testing.assert_array_equal(result[key], tensor)
    for sizes in ([5, 0, 2], [0, 0, 3], [3, 0, 5], [-1, 0, 3]):
        with pytest.raises(HarnessError, match="status 1"):
            compiled.run(
                sizes=np.array(sizes, dtype=np.int64), x=np.array(1.0, dtype=np.float32)
            )


@pytest.mark.parametrize(("height", "width"), [(2, 5), (7, 3), (3, 1)])
def test_resolve_grid_operands_through_views(
    tmp_path: Path, height: int, width: int
) -> None:
    model = _model(
        [
            helper.make_node("Concat", ["height", "width"], ["matrix"], axis=0),
            helper.make_node("Expand", ["x", "matrix"], ["base"]),
            helper.make_node("Squeeze", ["width"], ["count"]),
            helper.make_node("Range", ["start", "count", "step"], ["indices"]),
            helper.make_node("Cast", ["indices"], ["offsets"], to=TensorProto.FLOAT),
            helper.make_node("Add", ["base", "offsets"], ["values"]),
            helper.make_node(
                "Concat", ["height", "one", "width", "one"], ["target"], axis=0
            ),
            helper.make_node("Reshape", ["values", "target"], ["four"]),
            helper.make_node("Squeeze", ["four", "one"], ["volume"]),
            helper.make_node("Slice", ["volume", "zero", "one", "last"], ["y"]),
        ],
        [height, width, 1],
    )
    compiled = compile_onnx(model, tmp_path).load()
    for extra in (4, 17):
        x = np.array(1.25, dtype=np.float32)
        result = compiled.run(
            x=x, sizes=np.array([height, extra, width], dtype=np.int64)
        )
        expected = np.tile(x + np.arange(width, dtype=np.float32), (height, 1))
        np.testing.assert_array_equal(result["y"], expected[..., None])
        np.testing.assert_array_equal(result["free"], [extra])
        np.testing.assert_array_equal(result["equal"], [width == 3])


@pytest.mark.parametrize("kind", ["MatMul", "Concat"])
def test_nonempty_result_does_not_require_every_operand_nonempty(
    tmp_path: Path, kind: str
) -> None:
    if kind == "MatMul":
        nodes = [
            helper.make_node("Concat", ["three", "width"], ["lhs"], axis=0),
            helper.make_node("Concat", ["width", "three"], ["rhs"], axis=0),
            helper.make_node("Expand", ["x", "lhs"], ["left"]),
            helper.make_node("Expand", ["x", "rhs"], ["right"]),
            helper.make_node("MatMul", ["left", "right"], ["product"]),
            helper.make_node("Reshape", ["product", "rhs"], ["y"]),
        ]
        shape = [3, 3]
    else:
        nodes = [
            helper.make_node("Expand", ["x", "width"], ["left"]),
            helper.make_node("Expand", ["x", "three"], ["right"]),
            helper.make_node("Concat", ["left", "right"], ["product"], axis=0),
            helper.make_node("Reshape", ["product", "width"], ["y"]),
        ]
        shape = [3]
    model = _model(nodes, shape)
    feeds = {
        "sizes": np.array([1, 2, 0], dtype=np.int64),
        "x": np.array(1.0, dtype=np.float32),
    }
    expected = ReferenceEvaluator(model).run(None, feeds)
    assert isinstance(expected, list)
    assert expected[0].shape == tuple(shape)
    with pytest.raises(CompileError, match="Expand"):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize(
    ("batch", "spatial", "corners"),
    [
        (3, (8, 11), 0),
        (3, (7, 3), 1),
        (1, (2, 3, 7), 0),
        (4, (1, 6, 8), 1),
        (2, (3, 6, 3), 1),
    ],
)
def test_schema_generated_affine_grid_at_other_extents(
    tmp_path: Path, batch: int, spatial: tuple[int, ...], corners: int
) -> None:
    rank = len(spatial)
    theta_shape = (batch, rank, rank + 1)
    node = helper.make_node("AffineGrid", ["x", "s"], ["y"], align_corners=corners)
    expanded = function_model(
        node,
        "",
        20,
        [
            helper.make_tensor_type_proto(TensorProto.FLOAT, list(theta_shape)),
            helper.make_tensor_type_proto(TensorProto.INT64, [rank + 2]),
        ],
    )
    assert expanded is not None
    model = expanded.model
    output = model.graph.output[0]
    output.CopyFrom(_tensor(output.name, TensorProto.FLOAT, [batch, *spatial, rank]))
    theta, size = (entry.name for entry in model.graph.input)
    compiled = compile_onnx(model, tmp_path).load()
    reference = ReferenceEvaluator(model)
    rng = np.random.default_rng(1285)
    for channels in (1, 7, 31):
        feeds = {
            theta: rng.uniform(-1, 1, size=theta_shape).astype(np.float32),
            size: np.array([batch, channels, *spatial], dtype=np.int64),
        }
        expected = reference.run(None, feeds)
        assert isinstance(expected, list)
        np.testing.assert_allclose(
            compiled.run(feeds)[output.name], expected[0], rtol=1e-3, atol=1e-7
        )
        feeds[size][-1] += 1
        with pytest.raises(HarnessError, match="status 1"):
            compiled.run(feeds)


@pytest.mark.parametrize(
    ("opset", "perm", "axes"),
    [
        (11, None, [0, 3]),
        (13, [1, 2, 0], [1, -1]),
        (21, [2, 0, 1], [-3]),
        (21, [0, 2, 1], [1, 3]),
    ],
)
def test_invert_transpose_and_inserted_axes_with_runtime_extent_guards(
    tmp_path: Path, opset: int, perm: list[int] | None, axes: list[int]
) -> None:
    base = np.full((2, 5, 3), 3.25, dtype=np.float32)
    expected = np.expand_dims(np.transpose(base, perm), axis=tuple(axes))
    transpose = helper.make_node("Transpose", ["matrix"], ["transposed"], perm=perm)
    expand = (
        helper.make_node("Unsqueeze", ["transposed"], ["y"], axes=axes)
        if opset < 13
        else helper.make_node("Unsqueeze", ["transposed", "axes"], ["y"])
    )
    model = helper.make_model(
        helper.make_graph(
            [
                helper.make_node("Gather", ["sizes", "order"], ["dims"]),
                helper.make_node("Expand", ["x", "dims"], ["filled"]),
                helper.make_node("Reshape", ["filled", "dims"], ["matrix"]),
                transpose,
                expand,
                helper.make_node("Less", ["dims", "limits"], ["comparisons"]),
                helper.make_node("Identity", ["sizes"], ["unmodified"]),
            ],
            "reordered",
            [
                _tensor("sizes", TensorProto.INT64, [5]),
                _tensor("x", TensorProto.FLOAT, []),
            ],
            [
                _tensor("y", TensorProto.FLOAT, expected.shape),
                _tensor("comparisons", TensorProto.BOOL, [3]),
                _tensor("unmodified", TensorProto.INT64, [5]),
            ],
            initializer=[
                helper.make_tensor("order", TensorProto.INT64, [3], [4, 1, 3]),
                helper.make_tensor("limits", TensorProto.INT64, [3], [3, 5, 4]),
                helper.make_tensor("axes", TensorProto.INT64, [len(axes)], axes),
            ],
        ),
        opset_imports=[helper.make_opsetid("", opset)],
    )
    compiled = compile_onnx(model, tmp_path).load()
    scalar = np.asarray(3.25, dtype=np.float32)
    for spare in (-100, 0, 44):
        sizes = np.asarray([spare, 5, -spare, 3, 2], dtype=np.int64)
        outputs = compiled.run(x=scalar, sizes=sizes)
        np.testing.assert_array_equal(outputs["y"], expected)
        np.testing.assert_array_equal(outputs["comparisons"], [True, False, True])
        np.testing.assert_array_equal(outputs["unmodified"], sizes)
    for invalid in ([0, 2, 0, 3, 5], [0, 5, 0, 0, 2], [0, -1, 0, 3, 2]):
        with pytest.raises(HarnessError, match="status 1"):
            compiled.run(x=scalar, sizes=np.asarray(invalid, dtype=np.int64))
