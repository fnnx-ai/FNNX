"""What the producer writes into the archive: an uncompressed ustar tar, with no header
member of its own, and the environment it declares."""

import json
import os
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from fnnx import __version__ as fnnx_version
from fnnx.envs._common import select_pip_deps
from fnnx.extras.builder import File, PyfuncBuilder, PyFuncSpec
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


if __name__ == "__main__":
    unittest.main()
