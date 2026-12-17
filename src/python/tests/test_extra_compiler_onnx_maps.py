from __future__ import annotations

import json
import shutil
import tarfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import TensorProto as T, save_model
from test_extra_compiler_dictionary import _model

from fnnx.dtypes import DtypesManager, NDContainer
from fnnx.extras.builder import OnnxBuilder
from fnnx.extras.compilers.c import compile_bundle
from fnnx.extras.pydantic_models.manifest import NDJSON
from fnnx.runtime import Runtime

_TYPES: dict[int, str] = {
    T.INT64: "int64",
    T.STRING: "string",
    T.DOUBLE: "float64",
    T.FLOAT: "float32",
}


def _archive(tmp_path: Path, key: int, value: int) -> Path:
    vocabulary = (
        {"string_vocabulary": ["b", "a"]}
        if key == T.STRING
        else {"int64_vocabulary": [7, -3]}
    )
    model = _model("DictVectorizer", key, value, (value, [1, 2]), **vocabulary)
    source = tmp_path / "vectorize.onnx"
    save_model(model, source)
    builder = OnnxBuilder(str(source))
    builder.add_map_input("payload")
    builder.add_output(
        NDJSON(
            name="out",
            content_type="NDJSON",
            dtype=f"Array[{_TYPES[value]}]",
            shape=[1, 2],
        )
    )
    target = tmp_path / "vectorize.fnnx"
    builder.save(str(target))
    return target


@pytest.mark.parametrize("key,keys", [(T.STRING, ["a", "b"]), (T.INT64, [-3, 7])])
def test_packaged_map_runtime(tmp_path: Path, key: int, keys: list[str | int]) -> None:
    pytest.importorskip("onnxruntime")
    archive = _archive(tmp_path, key, T.FLOAT)
    dtype = f"ext::onnx_map_{_TYPES[key]}_float32"
    with tarfile.open(archive) as tar:
        member = tar.extractfile("dtypes.json")
        assert member is not None
        schemas = json.load(member)
    assert list(schemas) == [dtype]
    manager = DtypesManager(schemas, {})
    runtime = Runtime(str(archive))
    data = {"keys": keys, "values": [3, 1.25]}
    typed = NDContainer(data, f"NDContainer[{dtype}]", manager)
    for payload in (data, typed):
        result = runtime.compute({"payload": payload}, {})["out"]
        np.testing.assert_array_equal(result, [[1.25, 3]])
        assert result.dtype == np.float32

    with pytest.raises(ValueError, match="equal lengths"):
        runtime.compute({"payload": {"keys": keys, "values": [3]}}, {})
    typed.data[0]["keys"] = [keys[0], keys[0]]
    with pytest.raises(ValueError, match="not unique"):
        runtime.compute({"payload": typed}, {})
    for malformed in (
        {"keys": keys, "values": [1, True]},
        {"keys": keys, "values": [1, 4e38]},
        {"keys": [2**63], "values": [1]},
        {"keys": [keys[0], keys[0]], "values": [1, 2]},
        {**data, "other": 3},
    ):
        with pytest.raises(ValueError):
            NDContainer(malformed, dtype, manager)


@pytest.mark.skipif(shutil.which("cc") is None, reason="requires a C compiler")
@pytest.mark.parametrize(
    "key,value,item",
    [
        (T.STRING, T.DOUBLE, 1 + 2**-38),
        (T.STRING, T.INT64, 2**62 + 1),
        (T.INT64, T.FLOAT, 1.25),
        (T.INT64, T.DOUBLE, 1 + 2**-38),
        (T.INT64, T.STRING, "a\0🦊"),
    ],
)
def test_packaged_map_to_c(
    tmp_path: Path, key: int, value: int, item: int | float | str
) -> None:
    archive = _archive(tmp_path, key, value)
    native = compile_bundle(archive, tmp_path).load()
    result = native.run(payload={"a" if key == T.STRING else -3: item})["out"]
    np.testing.assert_array_equal(result, [["" if value == T.STRING else 0, item]])


@pytest.mark.parametrize("key,value", [(T.INT32, T.FLOAT), (T.INT64, T.BOOL)])
def test_unsupported_map_types(tmp_path: Path, key: int, value: int) -> None:
    source = tmp_path / "invalid.onnx"
    save_model(_model("DictVectorizer", key, value), source)
    with pytest.raises(ValueError, match="supported scalar ONNX map"):
        OnnxBuilder(str(source)).add_map_input("payload")


def test_reject_invalid_bindings(tmp_path: Path) -> None:
    source = tmp_path / "map.onnx"
    model = _model("DictVectorizer", T.INT64, T.STRING)
    model.graph.output[0].type.CopyFrom(model.graph.input[0].type)
    save_model(model, source)
    builder = OnnxBuilder(str(source))
    dtype = "ext::onnx_map_int64_string"
    spec = NDJSON(
        name="payload", content_type="NDJSON", dtype=f"NDContainer[{dtype}]", shape=[1]
    )
    with pytest.raises(ValueError, match="no FNNX dtype"):
        builder.add_output(spec)
    with pytest.raises(ValueError, match="shape"):
        builder.add_input(spec.model_copy(update={"shape": ["batch"]}))
    builder.define_dtype(dtype, {"type": "string"})
    with pytest.raises(ValueError, match="Conflicting"):
        builder.add_map_input("payload")

    model.graph.input[0].type.map_type.value_type.tensor_type.shape.dim.add(dim_value=2)
    save_model(model, source)
    with pytest.raises(ValueError, match="supported scalar ONNX map"):
        OnnxBuilder(str(source)).add_map_input("payload")
