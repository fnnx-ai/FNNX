from pathlib import Path
import re

import numpy as np
import pytest

pytest.importorskip("onnx")

from onnx import ModelProto, TensorProto, helper
from test_extra_compiler_bundle import _Node, _manifest_tensor, _spec, _write_bundle

from fnnx.extras.compilers.c import compile_bundle, compile_onnx, load_compiled

T = TensorProto


def _graph(types: tuple[int, ...], *, width: int | str = 3) -> ModelProto:
    nodes, inputs, outputs = [], [], []
    for i, dtype in enumerate(types):
        source, hidden, out = f"x{i}", f"h{i}", f"y{i}"
        inputs.append(helper.make_tensor_value_info(source, dtype, [width]))
        outputs.append(helper.make_tensor_value_info(out, dtype, [width]))
        nodes.extend(
            [
                helper.make_node("Identity", [source], [hidden]),
                helper.make_node("Identity", [hidden], [out]),
            ]
        )
    if not types:
        inputs.append(helper.make_tensor_value_info("x", T.FLOAT, [width]))
        outputs.append(helper.make_tensor_value_info("y", T.FLOAT, [width]))
        nodes.append(helper.make_node("Identity", ["x"], ["y"]))
    return helper.make_model(
        helper.make_graph(nodes, "ws", inputs, outputs),
        opset_imports=[helper.make_opsetid("", 18)],
    )


def test_empty_workspace_has_one_addressable_byte(tmp_path: Path) -> None:
    artifact = compile_onnx(_graph(()), tmp_path)
    ws = artifact.report["workspace"]
    assert ws["c_type"] == "ws_workspace_t"
    assert ws["parameter"] == "workspace"
    assert ws["host_bytes"] == ws["host_alignment"] == ws["reserved_bytes"] == 1
    assert ws["payload_bytes"] == ws["padding_bytes"] == 0
    assert ws["bytes_macro"] == "WS_WORKSPACE_BYTES"
    assert ws["alignment_macro"] == "WS_WORKSPACE_ALIGNMENT"
    header = artifact.header_path.read_text()
    assert "#define WS_WORKSPACE_BYTES sizeof(ws_workspace_t)" in header
    assert "if (workspace == NULL) return WS_ERROR_INVALID_ARGUMENT;" in header
    assert "unsigned char reserved;" in header
    assert header.count("ws_workspace_t* workspace)") == 2


def test_one_layout_accounts_for_padding_and_runtime_capacity(tmp_path: Path) -> None:
    artifact = compile_onnx(
        _graph((T.UINT8, T.DOUBLE, T.FLOAT), width="steps"),
        tmp_path,
        runtime_dims={"steps": 5},
    )
    ws = artifact.report["workspace"]
    assert ws["payload_bytes"] == artifact.report["memory"]["arena_bytes"] == 65
    assert ws["reserved_bytes"] == 0
    assert ws["host_bytes"] == ws["payload_bytes"] + ws["padding_bytes"]
    assert 0 < ws["padding_bytes"] < ws["host_alignment"]
    assert ws["host_bytes"] % ws["host_alignment"] == 0
    assert (
        ws["host_total_bytes"]
        == ws["host_bytes"] + artifact.report["memory"]["weights_bytes"]
    )
    header = artifact.header_path.read_text()
    for c_type, symbol in (
        ("double", "ws_t_h1"),
        ("float", "ws_t_h2"),
        ("uint8_t", "ws_t_h0"),
    ):
        assert header.count(f"    {c_type} {symbol}[5];") == 1
        assert f"workspace->{symbol}" in header
        assert f"static {c_type} {symbol}[" not in header
    assert "WS_TOTAL_BYTES (WS_WEIGHTS_BYTES + WS_WORKSPACE_BYTES)" in header


def test_user_identifiers_cannot_hide_workspace_abi(tmp_path: Path) -> None:
    model = _graph((T.FLOAT,))
    names = [
        "workspace",
        "ws_workspace_t",
        "WS_WORKSPACE_ALIGNMENT",
        "WS_WORKSPACE_BYTES",
        "WS_TOTAL_BYTES",
    ]
    for name in names:
        model.graph.input.append(helper.make_tensor_value_info(name, T.FLOAT, [3]))
    model.graph.output[0].name = model.graph.node[1].output[0] = "workspace_2"
    artifact = compile_onnx(model, tmp_path)
    ep = artifact.report["entrypoint"]
    chosen = [port["c_name"] for port in (*ep["inputs"], *ep["outputs"])]
    assert len(set(chosen)) == len(chosen)
    assert set(chosen).isdisjoint(names)
    header = artifact.header_path.read_text()
    assert "workspace->ws_t_h0" in header
    assert "ws_workspace_t* workspace)" in header


def test_pipeline_shares_the_final_planned_workspace(tmp_path: Path) -> None:
    model = _graph((T.FLOAT,))
    spec = _spec([3])
    nodes = [
        _Node(
            f"layer{i}", model, (f"v{i}",), (f"v{i + 1}",), (spec,), (spec,), opset=18
        )
        for i in range(5)
    ]
    bundle = _write_bundle(
        tmp_path / "chain.fnnx",
        nodes,
        [_manifest_tensor("v0")],
        [_manifest_tensor("v5")],
    )
    result = compile_bundle(bundle, tmp_path / "out", prefix="pipe")
    header = result.header_path.read_text()
    assert header.count("} pipe_workspace_t;") == 1
    assert len(result.report["nodes"]) > 1
    assert header.count("pipe_workspace_t* workspace)") == 2 * (
        1 + len(result.report["nodes"])
    )
    calls = re.findall(r"status = pipe_node_\w+_run\((.*?)\);", header, re.S)
    assert len(calls) >= len(result.report["nodes"])
    assert all(call.endswith(", workspace") for call in calls)
    assert (
        result.report["workspace"]["payload_bytes"]
        == result.report["memory"]["arena_bytes"]
    )
    assert result.report["memory_plan"]["saved_bytes"] > 0


def test_dimension_name_collision_maps_all_entrypoints(tmp_path: Path) -> None:
    model = _graph((T.FLOAT,), width="workspace_t")
    dims = {"workspace_t": 5}
    direct = compile_onnx(model, tmp_path / "direct", prefix="dim", runtime_dims=dims)
    spec = _spec(["workspace_t"])
    bundle = _write_bundle(
        tmp_path / "wrap.fnnx",
        [
            _Node(
                "layer", model, ("workspace",), ("result",), (spec,), (spec,), opset=18
            )
        ],
        [_manifest_tensor("workspace")],
        [_manifest_tensor("result")],
    )
    pipeline = compile_bundle(
        bundle, tmp_path / "pipeline", prefix="dim", runtime_dims=dims
    )
    for artifact in (direct, pipeline):
        dim = artifact.report["runtime_dims"][0]
        assert dim["name"] == "workspace_t"
        assert dim["parameter"] == "dim_workspace_t_2"
        assert "int32_t dim_workspace_t_2" in artifact.header_path.read_text()
    x = np.arange(2, dtype=np.float32)
    np.testing.assert_array_equal(
        load_compiled(direct.header_path).run({"x0": x})["y0"], x
    )
    native = load_compiled(pipeline.header_path)
    np.testing.assert_array_equal(native.run({"workspace": x})["result"], x)
    np.testing.assert_array_equal(native.run_node("layer", {"x0": x})["y0"], x)
