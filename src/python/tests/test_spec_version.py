import json
import tarfile
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any

from fnnx.artifact import SPEC_VERSION, warn_if_newer_spec
from fnnx.device import DeviceMap
from fnnx.extras.builder import PyfuncBuilder, PyFuncSpec
from fnnx.extras.pydantic_models.manifest import JSON
from fnnx.handlers.local import LocalHandler
from fnnx.spec import schema

_MODEL = """
from fnnx.variants.pyfunc import SyncPyFunc


class Model(SyncPyFunc):
    def warmup(self):
        pass

    def compute(self, inputs, dynamic_attributes):
        return {"y": inputs["x"]}
"""


def _newer(index: int) -> str:
    parts = [int(part) for part in SPEC_VERSION.split(".")]
    # Two digits, so that comparing the versions as text gives the wrong order.
    parts[index] += 10
    return ".".join(str(part) for part in parts)


def _messages(manifest: dict[str, Any]) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_if_newer_spec(manifest)
    return [str(warning.message) for warning in caught]


class TestNewerSpecWarning(unittest.TestCase):
    def test_a_newer_version_warns_with_both_versions(self) -> None:
        for index in range(3):
            version = _newer(index)
            with self.subTest(version=version):
                (message,) = _messages({"spec_version": version})
                self.assertIn(version, message)
                self.assertIn(SPEC_VERSION, message)

    def test_a_known_older_or_unknown_version_is_silent(self) -> None:
        self.assertEqual(_messages({}), [])
        for version in (SPEC_VERSION, "0.1.99", None, "", "next", "99", "99.0.0-rc1"):
            with self.subTest(version=version):
                self.assertEqual(_messages({"spec_version": version}), [])


class TestSpecVersionOfAnArtifact(unittest.TestCase):
    def _build(self, root: Path) -> Path:
        source = root / "model.py"
        source.write_text(_MODEL, encoding="utf-8")
        builder = PyfuncBuilder(PyFuncSpec(str(source), "Model"))
        builder.set_producer_info("custom", "7.0")
        builder.define_dtype("ext::record", {"type": "object"})
        builder.add_input(JSON(name="x", content_type="JSON", dtype="ext::record"))
        builder.add_output(JSON(name="y", content_type="JSON", dtype="ext::record"))
        archive = root / "model.fnnx"
        builder.save(str(archive))
        artifact = root / "artifact"
        with tarfile.open(archive) as tar:
            tar.extractall(artifact)
        return artifact

    def _run(self, artifact: Path) -> list[str]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            handler = LocalHandler(str(artifact), DeviceMap("cpu", {}))
            self.assertEqual(handler.compute({"x": {"a": 1}}, {}), {"y": {"a": 1}})
        return [str(w.message) for w in caught if "FNNX spec" in str(w.message)]

    def test_the_builder_always_writes_the_version_it_implements(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = json.loads(
                (self._build(Path(directory)) / "manifest.json").read_text()
            )

        self.assertEqual(manifest["spec_version"], schema["version"])
        self.assertEqual(manifest["producer_name"], "custom")

    def test_the_version_never_stops_an_artifact_from_running(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = self._build(Path(directory))
            manifest_path = artifact / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            del manifest["spec_version"]
            for declared, expected_warnings in (
                ({}, 0),
                ({"spec_version": None}, 0),
                ({"spec_version": "0.1.0"}, 0),
                ({"spec_version": _newer(0)}, 1),
            ):
                with self.subTest(declared=declared):
                    manifest_path.write_text(json.dumps({**manifest, **declared}))
                    self.assertEqual(len(self._run(artifact)), expected_warnings)

    def test_a_manifest_patch_can_update_the_version(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            artifact = self._build(Path(directory))
            patch = [{"op": "replace", "path": "/spec_version", "value": _newer(1)}]
            (artifact / "manifest-a.patch.json").write_text(json.dumps(patch))

            (message,) = self._run(artifact)

        self.assertIn(_newer(1), message)


if __name__ == "__main__":
    unittest.main()
