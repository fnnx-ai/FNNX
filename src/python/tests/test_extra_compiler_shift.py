from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto as T, defs, helper

from fnnx.extras.compilers.c import CompileError, compile_onnx


def _model(dtype: int, version: int, rows: int, columns: int) -> ModelProto:
    return helper.make_model(
        helper.make_graph(
            [
                helper.make_node(
                    "BitShift", ["x", "counts"], [direction], direction=direction
                )
                for direction in ("LEFT", "RIGHT")
            ],
            "shifts",
            [
                helper.make_tensor_value_info("x", dtype, [rows, 1]),
                helper.make_tensor_value_info("counts", dtype, [columns]),
            ],
            [
                helper.make_tensor_value_info(name, dtype, [rows, columns])
                for name in ("LEFT", "RIGHT")
            ],
        ),
        opset_imports=[helper.make_opsetid("", version)],
    )


@pytest.mark.parametrize(
    "elem_type",
    [T.INT8, T.INT16, T.INT32, T.INT64, T.UINT8, T.UINT16, T.UINT32, T.UINT64],
)
def test_shift_sign_extension_and_discarded_bits(
    tmp_path: Path, elem_type: int
) -> None:
    dtype = helper.tensor_dtype_to_np_dtype(elem_type)
    signed = dtype.kind == "i"
    width = dtype.itemsize * 8
    if signed and defs.onnx_opset_version() < 28:
        pytest.skip("Signed shifts require BitShift-28")
    offset = 1 << (width - 1) if signed else 0
    modulus = 1 << width
    if width == 8:
        values = list(range(-offset, modulus - offset))
        shifts = values
    else:
        rng = np.random.default_rng(width)
        random = np.frombuffer(rng.bytes(31 * dtype.itemsize), dtype=dtype)
        values = [
            -offset,
            -offset + 1,
            0,
            1,
            modulus - offset - 1,
            *(int(v) for v in random),
        ]
        shifts = [
            -offset,
            0,
            1,
            width // 2,
            width - 1,
            width,
            width + 1,
            modulus - offset - 1,
        ]
        if signed:
            shifts.extend([-1, -width])
    model = _model(elem_type, defs.onnx_opset_version(), len(values), len(shifts))
    native = compile_onnx(model, tmp_path).load()
    result = native.run(
        x=np.asarray(values, dtype=dtype)[:, None],
        counts=np.asarray(shifts, dtype=dtype),
    )
    for direction in ("LEFT", "RIGHT"):
        expected = np.empty((len(values), len(shifts)), dtype=dtype)
        for i, value in enumerate(values):
            for j, amount in enumerate(shifts):
                shift = amount if 0 <= amount < width else width
                if direction == "LEFT":
                    expected[i, j] = ((value << shift) + offset) % modulus - offset
                else:
                    expected[i, j] = value >> shift
        np.testing.assert_array_equal(result[direction], expected)


def test_signed_shifts_before_opset_28_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(CompileError):
        compile_onnx(_model(T.INT32, 11, 2, 2), tmp_path)
