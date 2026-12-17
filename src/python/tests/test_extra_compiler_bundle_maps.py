from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import TensorProto as T, helper, save_model
from test_extra_compiler_bundle import _Node, _manifest_tensor, _spec, _write_bundle
from test_extra_compiler_category_mapper import _mapper
from test_extra_compiler_dictionary import _model
from test_extra_compiler_workspace_c import _COMPILERS, _build

from fnnx.extras.builder import OnnxBuilder
from fnnx.extras.compilers.c import CompileError, compile_bundle
from fnnx.extras.compilers.c.map_view import MapView
from fnnx.extras.pydantic_models.manifest import NDJSON

pytestmark = pytest.mark.skipif(not _COMPILERS, reason="requires a C compiler")
_MAP = "NDContainer[ext::onnx_map_string_float32]"


def test_map_builder_to_c_header(tmp_path: Path) -> None:
    model = _model(
        "DictVectorizer",
        T.STRING,
        T.FLOAT,
        (T.FLOAT, [1, 3]),
        string_vocabulary=["a", "c", "b"],
    )
    save_model(model, tmp_path / "vectorize.onnx")
    builder = OnnxBuilder(str(tmp_path / "vectorize.onnx"))
    builder.add_map_input("features")
    builder.add_output(
        NDJSON(name="out", content_type="NDJSON", dtype="Array[float32]", shape=[1, 3])
    )
    archive = tmp_path / "vectorize.fnnx"
    builder.save(str(archive))
    exported = compile_bundle(archive, tmp_path, prefix="vectorize")
    report = exported.report["entrypoint"]["inputs"][0]
    assert report["c_type"] == "fnnx_map_view"
    assert report["map_key"] == "object"
    assert report["map_key_c_type"] == "fnnx_string_view"
    assert report["map_value_c_type"] == "float"
    assert report["bytes"] == ctypes.sizeof(MapView)
    native = exported.load()
    values = {"b": 7.5, "a": 2}
    np.testing.assert_array_equal(native.run(features=values)["out"], [[2, 0, 7.5]])
    np.testing.assert_array_equal(
        native.run_node("model", x=values)["y"], [[2, 0, 7.5]]
    )


@pytest.mark.parametrize("compiler", _COMPILERS)
def test_map_feeds_string_pipeline(tmp_path: Path, compiler: str) -> None:
    cast = _model(
        "CastMap",
        T.INT64,
        T.FLOAT,
        (T.INT64, [1, 2]),
        cast_to="TO_INT64",
        map_form="DENSE",
    )
    encode = _mapper(
        T.INT64,
        [1, 2],
        cats_int64s=[1, 2],
        cats_strings=["one", "two"],
        default_string="?",
    )
    decode = _mapper(
        T.STRING,
        [1, 2],
        cats_int64s=[4, 5],
        cats_strings=["one", "two"],
        default_int64=0,
    )
    dtype = "NDContainer[ext::onnx_map_int64_float32]"
    ints = (_spec([1, 2], "int64"),)
    strings = (_spec([1, 2], "string"),)
    nodes = [
        _Node(
            "cast",
            cast,
            ("features",),
            ("ids",),
            ({"dtype": dtype, "shape": [1]},),
            ints,
        ),
        _Node("encode", encode, ("ids",), ("labels",), ints, strings),
        _Node("decode", decode, ("labels",), ("out",), strings, ints),
    ]
    bundle = _write_bundle(
        tmp_path / "model",
        nodes,
        [_manifest_tensor("features", [1]) | {"dtype": dtype}],
        [_manifest_tensor("out", [1, 2], "int64")],
    )
    exported = compile_bundle(bundle, tmp_path, prefix="labels")
    np.testing.assert_array_equal(
        exported.load().run(features={7: 1.5, 3: 2.0})["out"], [[5, 4]]
    )
    _build(
        compiler,
        tmp_path,
        ("labels",),
        """
#include "labels.h"
#include <assert.h>

int main(void) {
    labels_workspace_t workspace;
    int64_t keys[] = {7, 3};
    float values[] = {1.5f, 2.0f};
    const fnnx_map_view features = {keys, values, 2};
    int64_t out[2];
    assert(labels_run(&features, out, &workspace) == LABELS_OK);
    assert(out[0] == 5 && out[1] == 4);
    return 0;
}
""",
    )


@pytest.mark.parametrize(
    "dtype,shape",
    [
        ("NDContainer[ext::onnx_map_int64_float32]", [1]),
        (_MAP, [2]),
        ("Array[float32]", [1]),
    ],
)
def test_map_pipeline_rejects_mismatched_port(
    tmp_path: Path, dtype: str, shape: list[int]
) -> None:
    vectorize = _model(
        "DictVectorizer",
        T.STRING,
        T.FLOAT,
        (T.FLOAT, [1, 2]),
        string_vocabulary=["x", "y"],
    )
    node = _Node(
        "features",
        vectorize,
        ("input",),
        ("y",),
        ({"dtype": _MAP, "shape": [1]},),
        (_spec([1, 2]),),
    )
    bundle = _write_bundle(
        tmp_path / "model",
        [node],
        [_manifest_tensor("input", shape) | {"dtype": dtype}],
        [_manifest_tensor("y", [1, 2])],
    )
    with pytest.raises(CompileError, match="map"):
        compile_bundle(bundle, tmp_path)


def test_pipeline_string_views_do_not_accept_segmented_output(tmp_path: Path) -> None:
    spec = _spec([2], "string")
    strings = helper.make_tensor_value_info("x", T.STRING, [2])
    graph = helper.make_graph(
        [helper.make_node("StringConcat", ["x", "x"], ["y"])],
        "concat",
        [strings],
        [helper.make_tensor_value_info("y", T.STRING, [2])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)])
    node = _Node("concat", model, ("x",), ("y",), (spec,), (spec,))
    bundle = _write_bundle(
        tmp_path / "model",
        [node],
        [_manifest_tensor("x", [2], "string")],
        [_manifest_tensor("y", [2], "string")],
    )
    with pytest.raises(CompileError, match="single string view"):
        compile_bundle(bundle, tmp_path)


def test_packaged_map_feeds_sampler(tmp_path: Path) -> None:
    model = _model(
        "DictVectorizer", T.INT64, T.FLOAT, (T.FLOAT, [1, 3]), int64_vocabulary=[2, 1, 3]
    )
    model.graph.node[0].output[0] = "probabilities"
    model.graph.node.append(helper.make_node("Bernoulli", ["probabilities"], ["y"]))
    save_model(model, tmp_path / "sample.onnx")
    builder = OnnxBuilder(str(tmp_path / "sample.onnx"))
    builder.add_map_input("probabilities_by_id")
    builder.add_output(
        NDJSON(name="out", content_type="NDJSON", dtype="Array[float32]", shape=[1, 3])
    )
    builder.save(str(tmp_path / "sample.fnnx"))
    model_c = compile_bundle(tmp_path / "sample.fnnx", tmp_path).load()
    got = model_c.run(probabilities_by_id={1: 0.3, 2: 0.7}, rng=lambda seed, index: 0.5)
    np.testing.assert_array_equal(got["out"], [[1, 0, 0]])
