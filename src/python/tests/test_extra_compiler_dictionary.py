from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto as T, helper

from fnnx.extras.compilers.c import CompileError, compile_onnx, harness
from fnnx.extras.compilers.c.errors import HarnessError


def _model(
    op: str,
    key: int,
    value: int,
    output: tuple[int, list[int]] | None = None,
    **attrs: Any,
) -> ModelProto:
    domain = "ai.onnx.ml"
    return helper.make_model(
        helper.make_graph(
            [helper.make_node(op, ["x"], ["y"], domain=domain, **attrs)],
            "maps",
            [
                helper.make_value_info(
                    "x",
                    helper.make_map_type_proto(
                        key, helper.make_tensor_type_proto(value, [])
                    ),
                )
            ],
            [
                helper.make_tensor_value_info("y", *output)
                if output
                else helper.make_empty_tensor_value_info("y")
            ],
        ),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(domain, 1)],
        ir_version=8,
    )


@pytest.mark.parametrize("value", [T.INT64, T.FLOAT, T.DOUBLE])
def test_vectorize_string_keys(value: int, tmp_path: Path) -> None:
    model = _model(
        "DictVectorizer", T.STRING, value, string_vocabulary=["a\0", "", "a", "✅"]
    )
    native = compile_onnx(model, tmp_path).load()
    first = 2**62 + 1 if value == T.INT64 else 2.5
    result = native.run(x={"✅": 3, "a\0": first, "": -1})["y"]
    assert result.dtype == helper.tensor_dtype_to_np_dtype(value)
    np.testing.assert_array_equal(result, [[first, -1, 0, 3]])
    np.testing.assert_array_equal(native.run(x={})["y"], [[0, 0, 0, 0]])
    with pytest.raises(HarnessError, match="status"):
        native.run(x={"unknown": 1})


@pytest.mark.parametrize("value", [T.FLOAT, T.DOUBLE])
def test_infer_vectorized_map_inside_graph(value: int, tmp_path: Path) -> None:
    model = _model("DictVectorizer", T.INT64, value, int64_vocabulary=[2**62, 1, -3])
    model.graph.node[0].output[0] = "features"
    model.graph.node.append(helper.make_node("Neg", ["features"], ["y"]))
    native = compile_onnx(model, tmp_path).load()
    np.testing.assert_array_equal(
        native.run(x={-3: 4.5, 2**62: -0.5})["y"], [[0.5, 0, -4.5]]
    )


@pytest.mark.parametrize("op", ["DictVectorizer", "CastMap"])
def test_scatter_string_values(op: str, tmp_path: Path) -> None:
    attrs = (
        dict(int64_vocabulary=[0, 1, 2])
        if op == "DictVectorizer"
        else dict(map_form="SPARSE", max_map=3, cast_to="TO_STRING")
    )
    native = compile_onnx(_model(op, T.INT64, T.STRING, **attrs), tmp_path).load()
    result = native.run(x={2: "a\0b", 0: "🦊\0"})["y"]
    np.testing.assert_array_equal(result, np.array([["🦊\0", "", "a\0b"]], object))


def test_cast_map_sparse_integer_limits(tmp_path: Path) -> None:
    model = _model(
        "CastMap",
        T.INT64,
        T.FLOAT,
        (T.INT64, [5]),
        map_form="SPARSE",
        max_map=5,
        cast_to="TO_INT64",
    )
    native = compile_onnx(model, tmp_path).load()
    result = native.run(x={4: 2.75, 2: -4.5, 0: -(2**63)})["y"]
    np.testing.assert_array_equal(result, [-(2**63), 0, -4, 0, 2])
    for key in [-1, 5, 2**63 - 1]:
        with pytest.raises(HarnessError, match="status"):
            native.run(x={key: 1})
    for value in [np.nan, np.inf, -np.inf, float(2**63), -float(2**64)]:
        with pytest.raises(HarnessError, match="status"):
            native.run(x={1: value})


def test_cast_map_dense_orders_full_width_keys(tmp_path: Path) -> None:
    native = compile_onnx(
        _model("CastMap", T.INT64, T.FLOAT, (T.FLOAT, [1, 5])), tmp_path
    ).load()
    data = {2**63 - 1: 1, -1: 2, 2**63 - 2: 3, 0: 4, -(2**63): 5}
    np.testing.assert_array_equal(native.run(x=data)["y"], [[5, 2, 4, 3, 1]])
    for wrong_size in [{}, {**data, 1: 0}]:
        with pytest.raises(HarnessError, match="status"):
            native.run(x=wrong_size)


def test_cast_map_explicit_dense_width(tmp_path: Path) -> None:
    model = _model("CastMap", T.INT64, T.FLOAT)
    model.graph.output[0].CopyFrom(
        helper.make_tensor_value_info("y", T.FLOAT, [1, "N"])
    )
    with pytest.raises(CompileError, match="fixed output width"):
        compile_onnx(model, tmp_path)
    native = compile_onnx(model, tmp_path, dim_bindings={"N": 2}).load()
    np.testing.assert_array_equal(native.run(x={7: 1.5, 1: 4.0})["y"], [[4.0, 1.5]])
    with pytest.raises(HarnessError, match="status"):
        native.run(x={7: 1.5})


def test_cast_map_bounded_dense_width(tmp_path: Path) -> None:
    model = _model("CastMap", T.INT64, T.FLOAT)
    model.graph.output[0].CopyFrom(helper.make_tensor_value_info("y", T.FLOAT, ["N"]))
    native = compile_onnx(model, tmp_path, runtime_dims={"N": 6}).load()
    for count in range(1, 7):
        data = {count - i: float(i) for i in range(count)}
        result = native.run(x=data, dims={"N": count})["y"]
        np.testing.assert_array_equal(result, np.arange(count)[::-1])
    with pytest.raises(HarnessError, match="status"):
        native.run(x={7: 1.5}, dims={"N": 2})


def test_empty_dense_cast_map(tmp_path: Path) -> None:
    model = _model("CastMap", T.INT64, T.FLOAT, (T.FLOAT, [0]))
    assert compile_onnx(model, tmp_path).load().run(x={})["y"].shape == (0,)


@pytest.mark.parametrize(
    "model",
    [
        _model("DictVectorizer", T.INT64, T.INT64, int64_vocabulary=[1]),
        _model("DictVectorizer", T.INT64, T.FLOAT, string_vocabulary=["x"]),
        _model("DictVectorizer", T.INT64, T.FLOAT, int64_vocabulary=[1, 1]),
        _model(
            "DictVectorizer",
            T.INT64,
            T.FLOAT,
            int64_vocabulary=[1],
            string_vocabulary=["x"],
        ),
        _model(
            "DictVectorizer", T.INT64, T.FLOAT, (T.FLOAT, [2]), int64_vocabulary=[1]
        ),
        _model("CastMap", T.INT64, T.FLOAT),
        _model("CastMap", T.STRING, T.FLOAT, (T.FLOAT, [1])),
        _model("CastMap", T.INT64, T.DOUBLE, (T.FLOAT, [1])),
        _model("CastMap", T.INT64, T.FLOAT, (T.INT64, [1])),
        _model("CastMap", T.INT64, T.FLOAT, (T.FLOAT, [2, 3])),
        _model("CastMap", T.INT64, T.FLOAT, map_form="SPARSE", max_map=-1),
        _model("CastMap", T.INT64, T.FLOAT, map_form="SPARSE", max_map=1.5),
        _model("CastMap", T.INT64, T.FLOAT, (T.FLOAT, [2**62])),
        _model("CastMap", T.INT64, T.FLOAT, map_form="SPARSE", max_map=2**62),
        _model("CastMap", T.INT64, T.FLOAT, map_form="BAD"),
        _model("CastMap", T.INT64, T.FLOAT, map_form="SPARSE", cast_to="TO_BOOL"),
    ],
)
def test_invalid_map_layout(model: ModelProto, tmp_path: Path) -> None:
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("compiler", [c for c in ("gcc", "clang") if shutil.which(c)])
def test_bad_map_descriptors_and_reuse(compiler: str, tmp_path: Path) -> None:
    compile_onnx(
        _model("CastMap", T.INT64, T.FLOAT, (T.FLOAT, [2])), tmp_path, prefix="dense"
    )
    compile_onnx(
        _model("CastMap", T.INT64, T.FLOAT, map_form="SPARSE", max_map=2),
        tmp_path,
        prefix="sparse",
    )
    compile_onnx(
        _model("DictVectorizer", T.STRING, T.FLOAT, string_vocabulary=["", "b"]),
        tmp_path,
        prefix="vocab",
    )
    source = tmp_path / "test.c"
    source.write_text(
        """
#define DENSE_IMPLEMENTATION
#include "dense.h"
#define SPARSE_IMPLEMENTATION
#include "sparse.h"
#define VOCAB_IMPLEMENTATION
#include "vocab.h"
int main(void) {
    dense_workspace_t d;
    sparse_workspace_t s;
    vocab_workspace_t v;
    int64_t keys[] = {1, 1};
    float values[] = {7, 8}, out[2];
    fnnx_map_view m = {keys, values, 2};
    fnnx_string_view names[2] = {{NULL, 0}, {NULL, 0}};
    memset(&s, 0xff, sizeof(s));
    if (!dense_run(NULL, out, &d)) return 1;
    if (!dense_run(&m, out, &d) || !sparse_run(&m, out, &s)) return 2;
    keys[1] = 0;
    if (sparse_run(&m, out, &s) || out[0] != 8 || out[1] != 7) return 3;
    m.count = SIZE_MAX;
    if (!sparse_run(&m, out, &s)) return 4;
    m.count = 2;
    m.keys = names;
    if (!vocab_run(&m, out, &v)) return 5;
    names[1].length = 1;
    if (!vocab_run(&m, out, &v)) return 6;
    m.values = NULL;
    if (!vocab_run(&m, out, &v)) return 7;
    m.keys = NULL;
    m.count = 0;
    if (vocab_run(&m, out, &v) || out[0] || out[1]) return 8;
    return 0;
}
""",
        encoding="ascii",
    )
    binary = tmp_path / "test"
    subprocess.run(
        [compiler, *harness.STRICT_FLAGS, "-pedantic-errors", source, "-o", binary],
        check=True,
    )
    subprocess.run([binary], check=True)
