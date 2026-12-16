import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, NodeProto, TensorProto as T, helper, numpy_helper

from fnnx.extras.compilers.c import CompileError, compile_onnx, harness
from fnnx.extras.compilers.c.errors import HarnessError
from fnnx.extras.compilers.c.string_view import StringView


def _model(
    nodes: list[NodeProto],
    inputs: dict[str, tuple[int, list[int | str]]],
    outputs: dict[str, tuple[int, list[int | str]]],
    initializer: tuple[T, ...] = (),
) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            nodes,
            "words",
            [
                helper.make_tensor_value_info(name, *spec)
                for name, spec in inputs.items()
            ],
            [
                helper.make_tensor_value_info(name, *spec)
                for name, spec in outputs.items()
            ],
            initializer=list(initializer),
        ),
        opset_imports=[helper.make_opsetid("", 21)],
    )


def _alias(extent: int | str) -> ModelProto:
    return _model([], {"x": (T.STRING, [extent])}, {"x": (T.STRING, [extent])})


def test_string_alias_runtime_batch_and_strided_input(tmp_path: Path) -> None:
    artifact = compile_onnx(_alias("batch"), tmp_path, runtime_dims={"batch": 8})
    assert artifact.report["entrypoint"]["inputs"][0]["bytes"] == 8 * ctypes.sizeof(
        StringView
    )
    native = artifact.load()
    values = np.array(["", "a\x00b", "a\x00", "🦊", "x" * 6000, "café"], object)
    for x in [values[::-1], values[:1], values[::2]]:
        np.testing.assert_array_equal(native.run(x=x)["x"], x)
    np.testing.assert_array_equal(
        native.run(x=["a\x00", "é".encode()])["x"], np.array(["a\x00", "é"], object)
    )


def test_equal_where_and_gather_borrow_inputs_and_constants(tmp_path: Path) -> None:
    data = np.array(["a\x00b", "a\x00", "", "é", "x" * 5000], object)
    model = _model(
        [
            helper.make_node("Equal", ["x", "constants"], ["mask"]),
            helper.make_node("Where", ["mask", "other", "constants"], ["chosen"]),
            helper.make_node("Gather", ["chosen", "order"], ["y"], axis=1),
        ],
        {"x": (T.STRING, [2, 1]), "other": (T.STRING, []), "order": (T.INT64, [3])},
        {"mask": (T.BOOL, [2, 5]), "y": (T.STRING, [2, 3])},
        (numpy_helper.from_array(data, "constants"),),
    )
    native = compile_onnx(model, tmp_path).load()
    x = np.array([["a\x00"], ["a\x00b"]], object)
    order = np.array([1, 0, 4], np.int64)
    result = native.run(x=x, other="🍎", order=order)
    np.testing.assert_array_equal(result["mask"], x == data)
    np.testing.assert_array_equal(
        result["y"], np.where(x == data, "🍎", data)[:, order]
    )


@pytest.mark.parametrize("value", [None, 123, b"\xff", chr(0xD800)])
def test_bad_string_inputs_do_not_coerce(value: object, tmp_path: Path) -> None:
    native = compile_onnx(_alias(1), tmp_path).load()
    with pytest.raises(HarnessError):
        native.run(x=np.array([value], object))


def test_string_cast_fails_closed(tmp_path: Path) -> None:
    model = _model(
        [helper.make_node("Cast", ["x"], ["y"], to=T.INT64)],
        {"x": (T.STRING, [2])},
        {"y": (T.INT64, [2])},
    )
    with pytest.raises(CompileError, match="Cast.*STRING"):
        compile_onnx(model, tmp_path)


@pytest.mark.parametrize("compiler", [c for c in ("clang", "gcc") if shutil.which(c)])
def test_string_headers_can_share_the_same_translation_unit(
    tmp_path: Path, compiler: str
) -> None:
    compile_onnx(_alias(1), tmp_path, prefix="copywords")
    data = np.array(["a\x00b"], object)
    model = _model(
        [helper.make_node("Equal", ["fnnx_string_view", "key"], ["y"])],
        {"fnnx_string_view": (T.STRING, [1])},
        {"y": (T.BOOL, [1])},
        (numpy_helper.from_array(data, "key"),),
    )
    compile_onnx(model, tmp_path, prefix="comparewords")
    source = tmp_path / "both.c"
    source.write_text(
        """
#define COPYWORDS_IMPLEMENTATION
#include "copywords.h"
#define COMPAREWORDS_IMPLEMENTATION
#include "comparewords.h"
int main(void) {
    const unsigned char bytes[] = {'a',0,'b'};
    fnnx_string_view x = {bytes, sizeof(bytes)}, y;
    uint8_t equal;
    if (copywords_run(&x, &y) || comparewords_run(&y, &equal) || !equal) return 1;
    if (COMPAREWORDS_WEIGHTS_BYTES != sizeof(x) + sizeof(bytes)) return 2;
    x.data = NULL;
    if (copywords_run(&x, &y) == COPYWORDS_OK) return 3;
    x.length = 0;
    return copywords_run(&x, &y);
}
""",
        encoding="ascii",
    )
    binary = tmp_path / "both"
    subprocess.run(
        [
            compiler,
            *harness.STRICT_FLAGS,
            "-pedantic-errors",
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
