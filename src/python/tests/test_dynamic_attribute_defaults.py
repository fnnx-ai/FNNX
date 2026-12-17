import asyncio
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from typing import Any, cast
from unittest import mock

from fnnx.dtypes import NDContainer
from fnnx.extras.builder import PyfuncBuilder, PyFuncSpec
from fnnx.extras.pydantic_models.manifest import JSON, Var
from fnnx.handlers.local import LocalHandler, LocalHandlerConfig
from fnnx.handlers.stdio.client import StdIOClient
from fnnx.ops._base import BaseOp, OpOutput
from fnnx.runtime import Runtime
from fnnx.spec import schema

ENV_VAR = "FNNX_TEST_ATTRIBUTE_DEFAULTS_ENV"

_ECHO_MODEL = f"""
import os

from fnnx.variants.pyfunc import SyncPyFunc


class Model(SyncPyFunc):
    def warmup(self):
        pass

    def compute(self, inputs, dynamic_attributes):
        return {{
            "y": {{
                "attributes": dict(dynamic_attributes),
                "env_var": os.environ.get({ENV_VAR!r}),
            }}
        }}
"""

_INPUTS: dict[str, Any] = {"x": {}}


def _build_echo_pyfunc(root: Path, attributes: list[Var]) -> str:
    source_path = root / "model.py"
    source_path.write_text(_ECHO_MODEL, encoding="utf-8")
    builder = PyfuncBuilder(PyFuncSpec(str(source_path), "Model"))
    builder.define_dtype("ext::record", {"type": "object"})
    builder.add_input(JSON(name="x", content_type="JSON", dtype="ext::record"))
    builder.add_output(JSON(name="y", content_type="JSON", dtype="ext::record"))
    for attribute in attributes:
        builder.add_dynamic_attribute(attribute)
    builder.add_env_var(Var(name=ENV_VAR, description="", default_value="from env"))
    artifact = root / "model.fnnx"
    builder.save(str(artifact))
    return str(artifact)


def _append_manifest_patch(artifact: str, patch: list[dict[str, Any]]) -> None:
    content = json.dumps(patch).encode()
    member = tarfile.TarInfo("manifest-defaults.patch.json")
    member.size = len(content)
    with tarfile.open(artifact, "a") as tar:
        tar.addfile(member, io.BytesIO(content))


def _runtime(test: unittest.TestCase, artifact: str, **config: Any) -> Runtime:
    runtime = Runtime(artifact, handler_config=LocalHandlerConfig(**config))
    handler = runtime.handler
    assert isinstance(handler, LocalHandler)
    test.addCleanup(handler.executor.shutdown)
    test.addCleanup(handler.op_executor.shutdown)
    return runtime


class TestPyfuncDynamicAttributeDefaults(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _echo_runtime(self, patch: list[dict[str, Any]] | None = None) -> Runtime:
        artifact = _build_echo_pyfunc(
            self.root,
            [
                Var(name="temperature", description="", default_value="0.1"),
                Var(name="mode", description=""),
            ],
        )
        if patch is not None:
            _append_manifest_patch(artifact, patch)
        return _runtime(self, artifact)

    def _attributes_seen(
        self, runtime: Runtime, dynamic_attributes: Any
    ) -> dict[str, str]:
        sync_result = runtime.compute(_INPUTS, dynamic_attributes)["y"]["attributes"]
        async_result = asyncio.run(runtime.compute_async(_INPUTS, dynamic_attributes))
        self.assertEqual(async_result["y"]["attributes"], sync_result)
        return sync_result

    def test_omitted_attribute_gets_its_default(self) -> None:
        runtime = self._echo_runtime()
        self.assertEqual(self._attributes_seen(runtime, {}), {"temperature": "0.1"})

    def test_none_is_accepted_as_no_attributes(self) -> None:
        runtime = self._echo_runtime()
        self.assertEqual(self._attributes_seen(runtime, None), {"temperature": "0.1"})

    def test_supplied_value_wins_over_the_default(self) -> None:
        runtime = self._echo_runtime()
        seen = self._attributes_seen(runtime, {"temperature": "0.9"})
        self.assertEqual(seen, {"temperature": "0.9"})

    def test_supplied_empty_string_is_kept(self) -> None:
        runtime = self._echo_runtime()
        self.assertEqual(
            self._attributes_seen(runtime, {"temperature": ""}), {"temperature": ""}
        )

    def test_attribute_without_default_stays_absent(self) -> None:
        runtime = self._echo_runtime()
        self.assertNotIn("mode", self._attributes_seen(runtime, {}))

    def test_undeclared_attribute_passes_through(self) -> None:
        runtime = self._echo_runtime()
        seen = self._attributes_seen(runtime, {"undeclared": "kept"})
        self.assertEqual(seen, {"temperature": "0.1", "undeclared": "kept"})

    def test_callers_mapping_is_not_changed(self) -> None:
        runtime = self._echo_runtime()
        dynamic_attributes = {"undeclared": "kept"}
        self._attributes_seen(runtime, dynamic_attributes)
        self.assertEqual(dynamic_attributes, {"undeclared": "kept"})

    def test_null_default_is_no_default(self) -> None:
        runtime = self._echo_runtime(
            [
                {
                    "op": "add",
                    "path": "/dynamic_attributes/-",
                    "value": {"name": "seed", "description": "", "default_value": None},
                }
            ]
        )
        self.assertEqual(self._attributes_seen(runtime, {}), {"temperature": "0.1"})

    def test_defaults_come_from_the_patched_manifest(self) -> None:
        runtime = self._echo_runtime(
            [
                {
                    "op": "replace",
                    "path": "/dynamic_attributes/0/default_value",
                    "value": "0.7",
                },
                {
                    "op": "add",
                    "path": "/dynamic_attributes/1/default_value",
                    "value": "fast",
                },
            ]
        )
        self.assertEqual(
            self._attributes_seen(runtime, {}), {"temperature": "0.7", "mode": "fast"}
        )

    def test_env_var_default_is_not_applied(self) -> None:
        self.assertNotIn(ENV_VAR, os.environ)
        environment_before = dict(os.environ)
        runtime = self._echo_runtime()

        sync_result = runtime.compute(_INPUTS, {})
        async_result = asyncio.run(runtime.compute_async(_INPUTS, {}))

        self.assertIsNone(sync_result["y"]["env_var"])
        self.assertIsNone(async_result["y"]["env_var"])
        self.assertEqual(dict(os.environ), environment_before)

    def test_worker_process_applies_defaults(self) -> None:
        artifact = _build_echo_pyfunc(
            self.root, [Var(name="temperature", description="", default_value="0.1")]
        )
        client = StdIOClient(
            [sys.executable, "-m", "fnnx.handlers.stdio.worker", "--model", artifact]
        )
        self.addCleanup(client.close)
        for handler in ("compute", "compute_async"):
            with self.subTest(handler=handler):
                omitted = client.request(
                    handler, {"inputs": _INPUTS, "dynamic_attributes": {}}, timeout=60
                )
                supplied = client.request(
                    handler,
                    {"inputs": _INPUTS, "dynamic_attributes": {"temperature": ""}},
                    timeout=60,
                )
                self.assertEqual(omitted["y"]["attributes"], {"temperature": "0.1"})
                self.assertEqual(supplied["y"]["attributes"], {"temperature": ""})


class _EchoAttributesOp(BaseOp):
    def warmup(self) -> "_EchoAttributesOp":
        self._warmed_up = True
        return self

    def compute(
        self, inputs: list[Any], dynamic_attributes: dict[str, str], **kwargs: Any
    ) -> OpOutput:
        resolved = self.extract_dynamic_attribute(dynamic_attributes)
        return OpOutput(
            [
                NDContainer(
                    data=[resolved],
                    dtype=self.output_specs[0]["dtype"],
                    dtypes_manager=self.dtypes_manager,
                )
            ]
        )

    async def compute_async(
        self, inputs: list[Any], dynamic_attributes: dict[str, str], **kwargs: Any
    ) -> OpOutput:
        return self.compute(inputs, dynamic_attributes, **kwargs)


def _echo_op_schema() -> dict[str, Any]:
    ops_schemas = cast(dict[str, dict[str, Any]], schema["ops"])
    op_schema = deepcopy(ops_schemas["ONNX_v1"])
    op_schema["properties"]["op"] = {"const": "EchoAttributes", "type": "string"}
    op_schema["properties"]["attributes"] = {"type": "object"}
    return op_schema


def _io(shape: list[int | str]) -> dict[str, Any]:
    return {"dtype": "NDContainer[ext::record]", "shape": shape}


def _write_echo_pipeline(root: Path) -> str:
    """Two nodes run the same echo op; the second pins `temperature`."""
    artifact = root / "pipeline.fnnx"
    artifact.mkdir()
    manifest = {
        "variant": "pipeline",
        "producer_name": "tests",
        "producer_version": "1.0",
        "producer_tags": [],
        "inputs": [{"name": "x", "content_type": "NDJSON", **_io([])}],
        "outputs": [
            {"name": name, "content_type": "NDJSON", **_io([])}
            for name in ("free", "pinned")
        ],
        "dynamic_attributes": [
            {"name": "temperature", "description": "", "default_value": "manifest"},
            {"name": "mode", "description": ""},
        ],
        "env_vars": [],
    }
    op_instance = {
        "id": "echo",
        "op": "EchoAttributes",
        "inputs": [_io([1])],
        "outputs": [_io([1])],
        "attributes": {},
        "dynamic_attributes": {
            "temperature": {"name": "temperature", "default_value": "op"},
            "mode": {"name": "mode", "default_value": "op"},
        },
    }
    nodes = [
        {
            "op_instance_id": "echo",
            "inputs": ["x"],
            "outputs": [output],
            "extra_dynattrs": extra_dynattrs,
        }
        for output, extra_dynattrs in (
            ("free", {}),
            ("pinned", {"temperature": "pinned"}),
        )
    ]
    documents = {
        "manifest.json": manifest,
        "ops.json": [op_instance],
        "variant_config.json": {"nodes": nodes},
        "dtypes.json": {"ext::record": {"type": "object"}},
    }
    for filename, document in documents.items():
        (artifact / filename).write_text(json.dumps(document), encoding="utf-8")
    return str(artifact)


class TestPipelineDynamicAttributeDefaults(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        with mock.patch.dict(
            cast(dict[str, Any], schema["ops"]), {"EchoAttributes": _echo_op_schema()}
        ):
            self.runtime = _runtime(
                self,
                _write_echo_pipeline(Path(directory.name)),
                extra_ops={"EchoAttributes": _EchoAttributesOp},
            )

    def _resolved_by_node(self, dynamic_attributes: dict[str, str]) -> dict[str, Any]:
        inputs: dict[str, Any] = {"x": [{}]}
        sync_result = self.runtime.compute(inputs, dynamic_attributes)
        async_result = asyncio.run(
            self.runtime.compute_async(inputs, dynamic_attributes)
        )
        resolved = {name: output.data[0] for name, output in sync_result.items()}
        self.assertEqual(
            {name: output.data[0] for name, output in async_result.items()}, resolved
        )
        return resolved

    def test_manifest_default_comes_before_the_op_default(self) -> None:
        self.assertEqual(
            self._resolved_by_node({})["free"],
            {"temperature": "manifest", "mode": "op"},
        )

    def test_caller_value_comes_before_both_defaults(self) -> None:
        self.assertEqual(
            self._resolved_by_node({"temperature": "caller", "mode": "caller"})["free"],
            {"temperature": "caller", "mode": "caller"},
        )

    def test_extra_dynattrs_pin_over_caller_and_defaults(self) -> None:
        for dynamic_attributes in ({}, {"temperature": "caller"}):
            with self.subTest(dynamic_attributes=dynamic_attributes):
                self.assertEqual(
                    self._resolved_by_node(dynamic_attributes)["pinned"],
                    {"temperature": "pinned", "mode": "op"},
                )


if __name__ == "__main__":
    unittest.main()
