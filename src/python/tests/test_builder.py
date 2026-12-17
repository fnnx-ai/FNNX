"""What the producer writes into the archive: an uncompressed ustar tar, with no header
member of its own, and the environment it declares."""

import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

from pydantic import ValidationError

from fnnx import __version__ as fnnx_version
from fnnx.envs._common import select_pip_deps
from fnnx.extras.builder import File, OnnxBuilder, PyfuncBuilder, PyFuncSpec
from fnnx.extras.pydantic_models.manifest import JSON, NDJSON, Var
from fnnx.spec import schema
from fnnx.validators.jsonschema import validate_jsonschema

USTAR_MAGIC = b"ustar\x0000"


class TestBuilderTarFormat(unittest.TestCase):
    def _build(self, root: Path) -> Path:
        source = root / "payload"
        source.mkdir()
        (source / "model.bin").write_bytes(b"weights")
        # A fractional mtime is what a PAX writer carries in an extended header.
        os.utime(source / "model.bin", (1_700_000_000.5, 1_700_000_000.5))

        archive = root / "model.fnnx"
        tar = File(str(archive))
        tar.create_file("manifest.json", "{}")
        tar.copy(str(source), "ops_artifacts/op")
        tar.close()
        return archive

    def test_archive_is_ustar_without_pax_members(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            archive = self._build(Path(directory))

            with open(archive, "rb") as handle:
                self.assertEqual(handle.read(512)[257:265], USTAR_MAGIC)

            with tarfile.open(archive, "r") as tar:
                names = tar.getnames()
                mtimes = [member.mtime for member in tar.getmembers()]

            self.assertNotIn("PaxHeader", " ".join(names))
            self.assertIn("ops_artifacts/op/model.bin", names)
            self.assertTrue(all(isinstance(mtime, int) for mtime in mtimes))

    def test_a_name_too_long_for_ustar_falls_back_to_a_pax_record(self) -> None:
        # A component over 100 bytes fits neither the name field nor a name/prefix split.
        long_name = "ops_artifacts/" + "n" * 120 + ".bin"
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "model.fnnx"
            tar = File(str(archive))
            tar.create_file(long_name, "weights")
            tar.close()

            with tarfile.open(archive, "r") as handle:
                self.assertIn(long_name, handle.getnames())


class _OwnDependenciesBuilder(PyfuncBuilder):
    """A downstream subclass written against the string-only signature."""

    def add_runtime_dependency(self, dep: str) -> None:  # type: ignore[override]
        self._rt_dependencies.append({"package": dep, "own": True})  # type: ignore[arg-type]

    def _make_env(self) -> dict[str, Any]:
        return {"own::env": {"dependencies": self._rt_dependencies}}


class TestRuntimeDependencies(unittest.TestCase):
    def _builder(
        self, builder_class: type[PyfuncBuilder] = PyfuncBuilder
    ) -> PyfuncBuilder:
        return builder_class(PyFuncSpec(__file__, "Unused"), python_version="3.11")

    def _saved_env_json(self, builder: PyfuncBuilder) -> str:
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "model.fnnx"
            builder.save(str(archive))
            with tarfile.open(archive, "r") as tar:
                env_file = tar.extractfile("env.json")
                assert env_file is not None
                return env_file.read().decode()

    def _saved_dependencies(self, builder: PyfuncBuilder) -> list[dict[str, Any]]:
        env = json.loads(self._saved_env_json(builder))["python3::conda_pip"]
        env_schemas = cast(dict[str, dict[str, Any]], schema["envs"])
        validate_jsonschema(env, env_schemas["python3::conda_pip"])
        return env["dependencies"]

    def test_string_only_calls_write_the_same_env_json_as_before(self) -> None:
        builder = self._builder()
        builder.add_build_dependency("pip==24.0")
        builder.add_runtime_dependency("numpy==2.0.0")
        builder.add_fnnx_runtime_dependency(core=True)

        self.assertEqual(
            self._saved_env_json(builder),
            '{"python3::conda_pip": {"python_version": "3.11", '
            '"build_dependencies": ["pip==24.0"], "dependencies": ['
            '{"package": "numpy==2.0.0", "extra_pip_args": null, "condition": null}, '
            f'{{"package": "fnnx[core]=={fnnx_version}", "extra_pip_args": null, '
            '"condition": null}], "conda_channels": null}}',
        )

    def test_each_condition_is_written(self) -> None:
        conditions: dict[str, list[str]] = {
            "accelerator": ["cuda", "vendor-npu"],
            "os": ["linux", "darwin"],
            "platform": ["x86_64"],
        }
        unset = dict.fromkeys(conditions)
        for name, values in conditions.items():
            with self.subTest(condition=name):
                builder = self._builder()
                builder.add_runtime_dependency("torch==2.3.0", **{name: values})  # type: ignore[arg-type]

                self.assertEqual(
                    self._saved_dependencies(builder),
                    [
                        {
                            "package": "torch==2.3.0",
                            "extra_pip_args": None,
                            "condition": {**unset, name: values},
                        }
                    ],
                )

    def test_extra_pip_args_alone_leave_the_condition_null(self) -> None:
        builder = self._builder()
        builder.add_runtime_dependency("torch==2.3.0", extra_pip_args="--no-deps")

        self.assertEqual(
            self._saved_dependencies(builder),
            [
                {
                    "package": "torch==2.3.0",
                    "extra_pip_args": "--no-deps",
                    "condition": None,
                }
            ],
        )

    def test_same_package_is_selected_by_accelerator(self) -> None:
        index = "--extra-index-url https://download.pytorch.org/whl/cu121"
        builder = self._builder()
        builder.add_runtime_dependency(
            "torch==2.3.0", extra_pip_args=index, accelerator=["cuda"]
        )
        builder.add_runtime_dependency("numpy==2.0.0")
        builder.add_runtime_dependency("torch==2.3.0", accelerator=["cpu"])

        dependencies = self._saved_dependencies(builder)

        self.assertEqual(
            [dependency["package"] for dependency in dependencies],
            ["torch==2.3.0", "numpy==2.0.0", "torch==2.3.0"],
        )
        numpy = {"package": "numpy==2.0.0", "extra_pip_args": None}
        self.assertEqual(
            select_pip_deps(dependencies, "cuda"),
            [{"package": "torch==2.3.0", "extra_pip_args": index}, numpy],
        )
        self.assertEqual(
            select_pip_deps(dependencies, "cpu"),
            [numpy, {"package": "torch==2.3.0", "extra_pip_args": None}],
        )

    def test_bare_string_condition_is_rejected_at_the_call(self) -> None:
        for name in ("accelerator", "os", "platform"):
            with self.subTest(condition=name):
                builder = self._builder()
                with self.assertRaisesRegex(ValidationError, name):
                    builder.add_runtime_dependency("torch", **{name: "linux"})  # type: ignore[arg-type]
                self.assertEqual(self._saved_dependencies(builder), [])

    def test_subclass_with_the_string_only_signature_still_works(self) -> None:
        builder = self._builder(_OwnDependenciesBuilder)
        builder.add_runtime_dependency("numpy==2.0.0")
        builder.add_fnnx_runtime_dependency()

        self.assertEqual(
            json.loads(self._saved_env_json(builder)),
            {
                "own::env": {
                    "dependencies": [
                        {"package": "numpy==2.0.0", "own": True},
                        {"package": f"fnnx=={fnnx_version}", "own": True},
                    ]
                }
            },
        )


class TestPyfuncArchive(unittest.TestCase):
    # Pins the bytes the builder writes. A new spec version changes it, because the manifest
    # states the version.
    ARCHIVE_SHA256 = "c478967bd820cdb8530a5e8d6adbd746853cac5906baad78655cee963219e9dd"

    def _build(self, root: Path) -> bytes:
        source = root / "pyfunc_source.py"
        source.write_text("class Model:\n    pass\n")
        extra = root / "extra.txt"
        extra.write_text("extra")
        os.chmod(extra, 0o644)
        os.utime(extra, (1_700_000_000, 1_700_000_000))

        builder = PyfuncBuilder(
            PyFuncSpec(str(source), "Model"),
            model_name="m",
            model_version="1",
            model_description="d",
            python_version="3.11",
        )
        builder.set_producer_info("producer", "1.0", ["tag"])
        builder.define_dtype("ext::record", {"type": "object"})
        builder.add_input(
            NDJSON(
                name="x",
                content_type="NDJSON",
                dtype="Array[float32]",
                shape=["batch", 3],
            )
        )
        builder.add_input(JSON(name="r", content_type="JSON", dtype="ext::record"))
        builder.add_output(
            NDJSON(
                name="y", content_type="NDJSON", dtype="Array[int64]", shape=["batch"]
            )
        )
        builder.add_dynamic_attribute(Var(name="attr", description="a"))
        builder.add_env_var(Var(name="ENV", description="e"))
        builder.set_extra_values({"k": 1})
        builder.add_file(str(extra), "extra.txt")
        builder.add_build_dependency("pip==24.0")
        builder.add_runtime_dependency("numpy==2.0.0")
        builder.add_fnnx_runtime_dependency(core=True)
        archive = root / "model.fnnx"
        builder.save(str(archive))
        return archive.read_bytes()

    def test_string_only_archive_is_byte_identical(self) -> None:
        with (
            patch("fnnx.__version__", "0.0.0"),
            tempfile.TemporaryDirectory() as directory,
        ):
            digest = hashlib.sha256(self._build(Path(directory))).hexdigest()

        self.assertEqual(digest, self.ARCHIVE_SHA256)

    def test_annotations_defaults_and_descriptions_are_written_only_when_set(self) -> None:
        annotations = {"example.org::owner:v1": "team-a"}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "pyfunc_source.py"
            source.write_text("class Model:\n    pass\n")
            builder = PyfuncBuilder(PyFuncSpec(str(source), "Model"))
            builder.define_dtype("ext::record", {"type": "object"})
            builder.add_input(
                JSON(
                    name="x",
                    content_type="JSON",
                    dtype="ext::record",
                    description="The record.",
                    annotations=annotations,
                )
            )
            builder.add_output(
                JSON(name="y", content_type="JSON", dtype="ext::record")
            )
            builder.add_env_var(Var(name="SET", description="", default_value=""))
            builder.add_env_var(Var(name="UNSET", description=""))
            archive = Path(directory) / "model.fnnx"
            builder.save(str(archive))
            with tarfile.open(archive) as tar:
                manifest_file = tar.extractfile("manifest.json")
                assert manifest_file is not None
                manifest = json.load(manifest_file)

        self.assertNotIn("annotations", manifest)
        x, y = manifest["inputs"][0], manifest["outputs"][0]
        self.assertEqual(x["description"], "The record.")
        self.assertEqual(x["annotations"], annotations)
        self.assertNotIn("description", y)
        self.assertNotIn("annotations", y)
        with_default, without_default = manifest["env_vars"]
        self.assertEqual(with_default["default_value"], "")
        self.assertNotIn("default_value", without_default)

    def test_producer_annotations_are_written_to_the_manifest(self) -> None:
        annotations = {"example.org::owner:v1": "team-a"}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "pyfunc_source.py"
            source.write_text("class Model:\n    pass\n")
            builder = PyfuncBuilder(PyFuncSpec(str(source), "Model"))
            builder.set_producer_info("producer", "1.0", annotations=annotations)
            archive = Path(directory) / "model.fnnx"
            builder.save(str(archive))
            with tarfile.open(archive) as tar:
                manifest_file = tar.extractfile("manifest.json")
                assert manifest_file is not None
                manifest = json.load(manifest_file)

        self.assertEqual(manifest["annotations"], annotations)
        validate_jsonschema(manifest, cast(dict[str, Any], schema["manifest"]))


class TestOnnxBuilderWithoutOnnx(unittest.TestCase):
    def test_missing_onnx_package_names_what_to_install(self) -> None:
        with patch.dict(sys.modules, {"onnx": None}):
            with self.assertRaisesRegex(ImportError, "pip install onnx"):
                OnnxBuilder("model.onnx")

    def test_importing_the_builder_loads_only_fnnx_modules_beyond_its_old_imports(
        self,
    ) -> None:
        # The builder's imports before the ONNX builder existed: luml derives a model's
        # dependencies from sys.modules, so the builder must not add a package to them.
        previous_imports = (
            "import tarfile, io, json, dataclasses, inspect, sys, pydantic, "
            "fnnx.variants.pyfunc, fnnx.extras.pydantic_models.manifest, "
            "fnnx.extras.pydantic_models.variants.pyfunc, "
            "fnnx.extras.pydantic_models.envs"
        )
        script = (
            f"{previous_imports}\n"
            "before = set(sys.modules)\n"
            "import fnnx.extras.builder\n"
            "print(json.dumps(sorted(set(sys.modules) - before)))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True
        )
        added_modules = json.loads(result.stdout)

        self.assertIn("fnnx.extras.builder", added_modules)
        self.assertEqual({name.split(".")[0] for name in added_modules}, {"fnnx"})
        self.assertNotIn("onnx", added_modules)


if __name__ == "__main__":
    unittest.main()
