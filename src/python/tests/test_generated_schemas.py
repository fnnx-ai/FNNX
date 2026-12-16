import importlib
import json
import tarfile
import unittest
from pathlib import Path
from typing import Any

from fnnx.extras.pydantic_models.manifest import Manifest
from fnnx.extras.pydantic_models.meta import MetaEntry
from fnnx.spec import schema
from fnnx.validators.jsonschema import validate_jsonschema
from fnnx.validators.model_schema import validate_manifest

PYTHON_ROOT = Path(__file__).parents[1]
PYDANTIC_MODELS_ROOT = PYTHON_ROOT / "fnnx" / "extras" / "pydantic_models"
MODEL_FIXTURES_ROOT = Path(__file__).parent / "models"
# Build the names so the source scan does not match its own targets.
REMOVED_ATTRIBUTES = (
    "_".join(("requires", "ort", "extensions")),  # noqa: FLY002
    "_".join(("use", "onnxruntime", "extensions")),  # noqa: FLY002
)


class TestGeneratedSchemas(unittest.TestCase):
    def test_every_copied_pydantic_module_imports(self) -> None:
        for path in sorted(PYDANTIC_MODELS_ROOT.rglob("*.py")):
            relative_module = path.relative_to(PYTHON_ROOT).with_suffix("")
            module_name = ".".join(relative_module.parts)
            with self.subTest(module=module_name):
                importlib.import_module(module_name)

    def test_schema_and_fixtures_do_not_use_removed_attributes(self) -> None:
        self.assertEqual(schema["version"], "0.2.0")

        roots = (
            PYTHON_ROOT / "fnnx",
            PYTHON_ROOT / "examples",
            Path(__file__).parent,
        )
        for root in roots:
            for path in root.rglob("*"):
                if path.suffix not in {".json", ".py"}:
                    continue
                contents = path.read_text(encoding="utf-8")
                for attribute in REMOVED_ATTRIBUTES:
                    with self.subTest(path=path, attribute=attribute):
                        self.assertNotIn(attribute, contents)

        tar_path = MODEL_FIXTURES_ROOT / "onnx_pipeline.fnnx.tar"
        with tarfile.open(tar_path, "r") as archive:
            ops_file = archive.extractfile("ops.json")
            if ops_file is None:
                self.fail("The tar fixture does not contain ops.json")
            ops = json.load(ops_file)

        for op in ops:
            for attribute in REMOVED_ATTRIBUTES:
                with self.subTest(op=op["id"], attribute=attribute):
                    self.assertNotIn(attribute, op["attributes"])


def _manifest(**extra: Any) -> dict[str, Any]:
    return {
        "variant": "pyfunc",
        "producer_name": "producer",
        "producer_version": "1",
        "producer_tags": [],
        "inputs": [{"name": "x", "content_type": "JSON", "dtype": "ext::x"}],
        "outputs": [
            {
                "name": "y",
                "content_type": "NDJSON",
                "dtype": "Array[float32]",
                "shape": [],
            }
        ],
        "dynamic_attributes": [{"name": "temperature", "description": ""}],
        "env_vars": [{"name": "LLM_BASE_URL", "description": ""}],
        **extra,
    }


_META_ENTRY: dict[str, Any] = {
    "id": "entry",
    "producer": "producer",
    "producer_version": "1",
    "producer_tags": [],
    "payload": {},
}


class TestAnnotationsAndDefaults(unittest.TestCase):
    def _annotated_manifests(self, annotations: Any) -> list[dict[str, Any]]:
        manifests = [_manifest(annotations=annotations)]
        for field in ("inputs", "outputs", "dynamic_attributes", "env_vars"):
            manifest = _manifest()
            manifest[field][0]["annotations"] = annotations
            manifests.append(manifest)
        return manifests

    def test_every_tagged_object_accepts_annotations(self) -> None:
        for annotations in ({"example.org::owner:v1": "team-a"}, {}, None):
            for manifest in self._annotated_manifests(annotations):
                with self.subTest(manifest=manifest):
                    validate_manifest(manifest)
                    round_trip = Manifest.model_validate(manifest).model_dump(
                        exclude_unset=True
                    )
                    self.assertEqual(round_trip, manifest)

            entry = {**_META_ENTRY, "annotations": annotations}
            validate_jsonschema(entry, schema["meta_entry"])
            self.assertEqual(
                MetaEntry.model_validate(entry).model_dump(exclude_unset=True), entry
            )

    def test_annotation_values_must_be_strings(self) -> None:
        for manifest in self._annotated_manifests({"example.org::owner:v1": 1}):
            with self.subTest(manifest=manifest), self.assertRaises(Exception):
                validate_manifest(manifest)

    def test_var_default_is_an_optional_string(self) -> None:
        for field in ("dynamic_attributes", "env_vars"):
            for default in ("0.1", "", None):
                with self.subTest(field=field, default=default):
                    manifest = _manifest()
                    manifest[field][0]["default_value"] = default
                    validate_manifest(manifest)

            manifest = _manifest()
            manifest[field][0]["default_value"] = 0.1
            with self.subTest(field=field), self.assertRaises(Exception):
                validate_manifest(manifest)

    def test_documents_without_the_new_fields_stay_valid(self) -> None:
        validate_manifest(_manifest())
        validate_jsonschema(_META_ENTRY, schema["meta_entry"])


if __name__ == "__main__":
    unittest.main()
