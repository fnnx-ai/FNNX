from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper, numpy_helper

from fnnx.extras.compilers.c import compile_onnx


def _recurrence(
    seed: np.typing.NDArray[np.float32 | np.float64],
    steps: int | str | None,
    *,
    capture: bool = False,
) -> ModelProto:
    tensor = helper.make_tensor_value_info
    initial = numpy_helper.from_array(seed, "seed")
    dtype = initial.data_type
    width = seed.size
    state = tensor("state", dtype, [width])
    update = tensor("update", dtype, [width])
    if steps is None:
        source = tensor("count", TensorProto.INT64, [])
        body = helper.make_graph(
            [
                helper.make_node("Identity", ["active"], ["again"]),
                helper.make_node("Neg", ["state"], ["update"]),
            ],
            "negate",
            [
                tensor("i", TensorProto.INT64, []),
                tensor("active", TensorProto.BOOL, []),
                state,
            ],
            [tensor("again", TensorProto.BOOL, []), update],
        )
        loop = helper.make_node("Loop", ["count", "", "seed"], ["result"], body=body)
    else:
        source = tensor("x", dtype, [steps, width])
        body = helper.make_graph(
            [
                helper.make_node(
                    "Add", ["state", "seed" if capture else "item"], ["update"]
                )
            ],
            "increment",
            [state, tensor("item", dtype, [width])],
            [update],
        )
        loop = helper.make_node(
            "Scan", ["seed", "x"], ["result"], body=body, num_scan_inputs=1
        )
    return helper.make_model(
        helper.make_graph(
            [loop], "seeded", [source], [tensor("result", dtype, [width])], [initial]
        ),
        opset_imports=[helper.make_opsetid("", 18)],
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("value", [-0.0, 0.0, -0.8125])
def test_uniform_loop_seed_has_exact_bits_for_every_parity(
    tmp_path: Path, dtype: type[np.float32 | np.float64], value: float
) -> None:
    seed = np.full(64, value, dtype=dtype)
    result = compile_onnx(_recurrence(seed, None), tmp_path)
    assert result.report["memory"]["weights_bytes"] == 0
    compiled = result.load()
    for steps in (0, 1, 4, 3, 0):
        out = compiled.run(count=np.array(steps, np.int64))["result"]
        assert out.tobytes() == (-seed if steps % 2 else seed).tobytes()


@pytest.mark.parametrize("steps", [0, 1, 4, 5, "T"])
def test_scan_reuses_state_output_for_seed_without_new_scratch(
    tmp_path: Path, steps: int | str
) -> None:
    seed = np.full(32, 0.125, dtype=np.float32)
    dims = {"T": 9} if steps == "T" else {}
    result = compile_onnx(_recurrence(seed, steps), tmp_path, runtime_dims=dims)
    # A single static step reads its seed directly, without an alternate state.
    assert result.report["memory"]["weights_bytes"] == (
        seed.nbytes if steps == 1 else 0
    )
    assert result.report["memory"]["arena_bytes"] == (0 if steps == 1 else seed.nbytes)
    compiled = result.load()
    for length in (steps,) if isinstance(steps, int) else (1, 9, 4, 3):
        data = np.arange(length * seed.size, dtype=seed.dtype).reshape(
            length, seed.size
        )
        actual = compiled.run(x=data)["result"]
        np.testing.assert_array_equal(actual, seed + data.sum(axis=0))


@pytest.mark.parametrize("values", [[0.0, -0.0], [1.0, 1.125], [np.nan, np.nan]])
def test_loop_retains_dense_storage_for_unsafe_seeds(
    tmp_path: Path, values: list[float]
) -> None:
    seed = np.tile(np.asarray(values, dtype=np.float32), 32)
    result = compile_onnx(_recurrence(seed, None), tmp_path)
    assert result.report["memory"]["weights_bytes"] == seed.nbytes
    assert (
        result.load().run(count=np.array(0, np.int64))["result"].tobytes()
        == seed.tobytes()
    )


def test_seed_captured_by_body_stays_immutable(tmp_path: Path) -> None:
    seed = np.full(32, -0.25, dtype=np.float64)
    result = compile_onnx(_recurrence(seed, 5, capture=True), tmp_path)
    compiled = result.load()
    for _ in range(2):
        actual = compiled.run(x=np.zeros((5, seed.size), dtype=seed.dtype))["result"]
        np.testing.assert_array_equal(actual, 6 * seed)
