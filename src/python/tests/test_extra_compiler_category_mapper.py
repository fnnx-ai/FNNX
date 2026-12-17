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

_DOMAIN = "ai.onnx.ml"


def _mapper(dtype: int, shape: list[int | str], **attrs: Any) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("CategoryMapper", ["x"], ["y"], domain=_DOMAIN, **attrs)],
            "categories",
            [helper.make_tensor_value_info("x", dtype, shape)],
            [helper.make_empty_tensor_value_info("y")],
        ),
        opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid(_DOMAIN, 1)],
    )


def test_category_mapper_string_keys_and_runtime_batch(tmp_path: Path) -> None:
    model = _mapper(
        T.STRING,
        ["batch", 3],
        cats_strings=["é", "", "a\0", "é", "a\0b"],
        cats_int64s=[0, 1, 2, -(2**63), 2**63 - 1],
        default_int64=-27,
    )
    native = compile_onnx(model, tmp_path, runtime_dims={"batch": 5}).load()
    x = np.array([["a", "a\0", "é"], ["a\0b", "", "🦊"]], dtype=object)
    want = np.array([[-27, 2, -(2**63)], [2**63 - 1, 1, -27]], np.int64)
    for count in (1, 2):
        result = native.run(x=x[:count])["y"]
        assert result.dtype == np.int64
        np.testing.assert_array_equal(result, want[:count])


def test_category_mapper_scalar_string_result(tmp_path: Path) -> None:
    model = _mapper(
        T.INT64,
        [],
        cats_int64s=[2**62, 2**62 + 1, -3, -3],
        cats_strings=["🦊", "", "a", "a\0"],
        default_string="é\0?",
    )
    native = compile_onnx(model, tmp_path).load()
    for key, expected in [(2**62, "🦊"), (2**62 + 1, ""), (-3, "a\0"), (0, "é\0?")]:
        result = native.run(x=np.array(key, np.int64))["y"]
        assert result.shape == ()
        assert result.item() == expected


@pytest.mark.parametrize("compiler", [c for c in ("gcc", "clang") if shutil.which(c)])
def test_category_views_survive_workspace_reuse(tmp_path: Path, compiler: str) -> None:
    model = _mapper(
        T.INT64, [2], cats_int64s=[5], cats_strings=["a\0b"], default_string="x\0"
    )
    compile_onnx(model, tmp_path, prefix="mapping")
    source = tmp_path / "test.c"
    source.write_text(
        r"""
#define MAPPING_IMPLEMENTATION
#include "mapping.h"
int main(void) {
    mapping_workspace_t workspace;
    fnnx_string_view first[2], second[2];
    int64_t keys[] = {5, 6};
    if (mapping_run(keys, first, &workspace)) return 1;
    keys[0] = 6;
    keys[1] = 5;
    if (mapping_run(keys, second, &workspace)) return 2;
    memset(&workspace, 0xff, sizeof(workspace));
    if (first[0].length != 3 || memcmp(first[0].data, "a\0b", 3)) return 3;
    if (first[1].length != 2 || memcmp(first[1].data, "x\0", 2)) return 4;
    return first[0].data != second[1].data || first[1].data != second[0].data;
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


@pytest.mark.parametrize(
    "attrs",
    [
        {},
        dict(default_string="?"),
        dict(default_int64=-1, default_string="?"),
        dict(default_int64=-1, cats_int64s=[1, 2]),
        dict(default_int64=-1, cats_strings=[1]),
        dict(default_int64=-1, unexpected=1),
        dict(default_int64=-1, cats_strings=[b"\xff"]),
    ],
)
def test_category_mapper_rejects_malformed_tables(
    tmp_path: Path, attrs: dict[str, Any]
) -> None:
    table = dict(cats_strings=["a"], cats_int64s=[1])
    model = _mapper(T.STRING, [1], **(table | attrs))
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("dtype,shape", [(T.STRING, [1]), (T.INT64, [2])])
def test_category_mapper_rejects_incompatible_outputs(
    tmp_path: Path, dtype: int, shape: list[int]
) -> None:
    model = _mapper(
        T.STRING, [1], cats_strings=["a"], cats_int64s=[1], default_int64=-1
    )
    model.graph.output[0].CopyFrom(helper.make_tensor_value_info("y", dtype, shape))
    with pytest.raises(CompileError):
        compile_onnx(model, tmp_path)
