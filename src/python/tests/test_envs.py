import json
from pathlib import Path
import tempfile
import unittest
from typing import Any
from unittest.mock import patch

from fnnx.device import DeviceMap
from fnnx.envs._common import (
    collect_index_options,
    select_pip_deps,
    split_index_options,
)
from fnnx.envs.base import BaseEnvManager
from fnnx.envs.conda import CondaLikeEnvManager
from fnnx.envs.uv import UvEnvManager
from fnnx.handlers.stdio import StdIOHandler, StdIOHandlerConfig


def _write_artifact(root: Path, environment: dict[str, Any]) -> Path:
    root.mkdir()
    documents: dict[str, Any] = {
        "manifest.json": {
            "variant": "pipeline",
            "producer_name": "tests",
            "producer_version": "1.0",
            "producer_tags": [],
            "inputs": [],
            "outputs": [],
            "dynamic_attributes": [],
            "env_vars": [],
        },
        "ops.json": [],
        "variant_config.json": {"nodes": []},
        "dtypes.json": {},
        "env.json": environment,
    }
    for filename, document in documents.items():
        (root / filename).write_text(json.dumps(document), encoding="utf-8")
    return root


class _UnexpectedEnvManager(BaseEnvManager):
    def __init__(
        self, env_spec: dict[str, Any], accelerator: str | None = None
    ) -> None:
        raise AssertionError("unsupported environments must not be provisioned")

    def ensure(self) -> None:
        raise AssertionError

    def python_cmd(self, argv: list[str]) -> list[str]:
        raise AssertionError


class TestEnvironmentKindSelection(unittest.TestCase):
    def test_stdio_rejects_and_names_unsupported_environment_kinds(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            artifact = _write_artifact(
                Path(temporary_directory) / "unsupported.fnnx",
                {"vendor::environment": {"setting": "value"}},
            )

            with self.assertRaisesRegex(
                RuntimeError, "unsupported.*vendor::environment"
            ):
                StdIOHandler(
                    str(artifact),
                    DeviceMap(accelerator="cpu", node_device_map={}),
                    StdIOHandlerConfig(
                        auto_cleanup=False, env_manager=_UnexpectedEnvManager
                    ),
                )

    def test_stdio_rejects_an_empty_environment_slot(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            artifact = _write_artifact(Path(temporary_directory) / "missing.fnnx", {})

            with self.assertRaisesRegex(RuntimeError, "unsupported.*none"):
                StdIOHandler(
                    str(artifact),
                    DeviceMap(accelerator="cpu", node_device_map={}),
                    StdIOHandlerConfig(
                        auto_cleanup=False, env_manager=_UnexpectedEnvManager
                    ),
                )


class TestEnvironmentConditions(unittest.TestCase):
    def test_platform_matching_requires_exact_case_insensitive_membership(self) -> None:
        dependencies = [
            {"package": "prefix", "condition": {"platform": ["x86"]}},
            {"package": "exact", "condition": {"platform": ["X86_64"]}},
            {"package": "unrestricted", "condition": {"platform": []}},
        ]

        with (
            patch("fnnx.envs._common.platform.machine", return_value="x86_64"),
            patch("fnnx.envs._common.platform.system", return_value="Linux"),
        ):
            selected = select_pip_deps(dependencies, accelerator="cpu")

        self.assertEqual(
            [dependency["package"] for dependency in selected],
            ["exact", "unrestricted"],
        )

    def test_accelerator_defaults_only_when_absent(self) -> None:
        dependencies = [
            {"package": "cpu-only", "condition": {"accelerator": ["cpu"]}}
        ]

        self.assertEqual(
            [
                dependency["package"]
                for dependency in select_pip_deps(dependencies, accelerator=None)
            ],
            ["cpu-only"],
        )
        self.assertEqual(select_pip_deps(dependencies, accelerator=""), [])


class TestEnvironmentManagerDefaults(unittest.TestCase):
    def test_conda_manager_defaults_only_when_fields_are_absent(self) -> None:
        environment = {
            "python_version": "",
            "build_dependencies": [],
            "dependencies": [{"package": "example==1"}],
        }
        with (
            patch.object(CondaLikeEnvManager, "_get_exe", return_value="conda"),
            patch("fnnx.envs.conda.get_python_version") as get_default_version,
        ):
            manager = CondaLikeEnvManager(environment, accelerator="")

        get_default_version.assert_not_called()
        self.assertEqual(manager.accelerator, "")
        self.assertEqual(manager.python_version, "")

    def test_conda_manager_uses_conda_forge_unless_channels_are_given(self) -> None:
        cases: list[tuple[dict[str, Any], list[str]]] = [
            ({}, ["conda-forge"]),
            ({"conda_channels": None}, ["conda-forge"]),
            ({"conda_channels": []}, ["conda-forge"]),
            ({"conda_channels": ["bioconda"]}, ["bioconda"]),
        ]
        for channels, expected in cases:
            with (
                self.subTest(channels=channels),
                patch.object(CondaLikeEnvManager, "_get_exe", return_value="conda"),
            ):
                manager = CondaLikeEnvManager({"python_version": "3.12", **channels})

                self.assertEqual(manager.channels, expected)

    def test_uv_manager_defaults_python_only_when_field_is_absent(self) -> None:
        environment = {
            "python_version": "",
            "build_dependencies": [],
            "dependencies": [{"package": "example==1"}],
        }
        with (
            patch.object(UvEnvManager, "_get_uv_exe", return_value="uv"),
            patch("fnnx.envs.uv.get_python_version") as get_default_version,
        ):
            manager = UvEnvManager(environment, accelerator="")

        get_default_version.assert_not_called()
        self.assertEqual(manager.accelerator, "")
        self.assertEqual(manager.python_version, "")


_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
_UV_PREFIX = ["uv", "run", "--no-project", "--isolated", "--python", "3.12"]


def _dependency(
    package: str, extra_pip_args: str | None = None, accelerator: str | None = None
) -> dict[str, Any]:
    dependency: dict[str, Any] = {"package": package}
    if extra_pip_args is not None:
        dependency["extra_pip_args"] = extra_pip_args
    if accelerator is not None:
        dependency["condition"] = {"accelerator": [accelerator]}
    return dependency


def _environment(dependencies: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "python_version": "3.12",
        "build_dependencies": [],
        "dependencies": dependencies,
        "conda_channels": ["conda-forge"],
    }


class TestIndexOptionParsing(unittest.TestCase):
    def test_every_spelling_gives_the_long_form(self) -> None:
        cases = {
            "--index-url https://a/simple": ["--index-url", "https://a/simple"],
            "--index-url=https://a/simple?b=c": ["--index-url", "https://a/simple?b=c"],
            "-i https://a/simple": ["--index-url", "https://a/simple"],
            "-ihttps://a/simple": ["--index-url", "https://a/simple"],
            "--extra-index-url 'https://a/simple'": [
                "--extra-index-url",
                "https://a/simple",
            ],
            "--extra-index-url=https://a/simple": [
                "--extra-index-url",
                "https://a/simple",
            ],
            "--find-links '/my wheels'": ["--find-links", "/my wheels"],
            "-f ./wheels": ["--find-links", "./wheels"],
            "--trusted-host a:8080": ["--trusted-host", "a:8080"],
            "--no-index": ["--no-index"],
        }
        for extra_pip_args, expected in cases.items():
            with self.subTest(extra_pip_args):
                self.assertEqual(split_index_options(extra_pip_args), ([expected], ""))

    def test_other_arguments_are_kept(self) -> None:
        unchanged = "--hash=sha256:aa  --config-settings='a=b c'"
        self.assertEqual(split_index_options(unchanged), ([], unchanged))
        self.assertEqual(split_index_options(None), ([], ""))
        self.assertEqual(
            split_index_options(f"{unchanged} --no-index --hash=sha256:bb"),
            (
                [["--no-index"]],
                "--hash=sha256:aa --config-settings='a=b c' --hash=sha256:bb",
            ),
        )

    def test_malformed_quoting_is_kept_without_index_options(self) -> None:
        for malformed in ("'unbalanced", "--no-index --extra-index-url 'https://a"):
            with self.subTest(malformed):
                self.assertEqual(split_index_options(malformed), ([], malformed))

    def test_comments_are_stripped_next_to_index_options(self) -> None:
        cases: dict[str, tuple[list[list[str]], str]] = {
            "--no-index # it's": ([["--no-index"]], ""),
            "--hash=sha256:aa --no-index\t#x": ([["--no-index"]], "--hash=sha256:aa"),
            "-f https://a/b.whl#sha256=cc": (
                [["--find-links", "https://a/b.whl#sha256=cc"]],
                "",
            ),
            "# --no-index": ([], "# --no-index"),
            "--hash=sha256:aa  # it's": ([], "--hash=sha256:aa  # it's"),
        }
        for extra_pip_args, expected in cases.items():
            with self.subTest(extra_pip_args):
                self.assertEqual(split_index_options(extra_pip_args), expected)

    def test_continued_lines_are_joined_next_to_index_options(self) -> None:
        options = [["--extra-index-url", "https://a"]]
        hashes = "--hash=sha256:aa --hash=sha256:bb"
        for extra_pip_args in (
            "--hash=sha256:aa \\\n    --hash=sha256:bb --extra-index-url https://a",
            "--hash=sha256:aa \\\n--extra-index-url https://a \\\n--hash=sha256:bb",
            "--hash=sha256:aa \\\r\n--hash=sha256:bb \\\r\n--extra-index-url=https://a",
        ):
            with self.subTest(extra_pip_args):
                self.assertEqual(split_index_options(extra_pip_args), (options, hashes))

        unchanged = "--hash=sha256:aa \\\n    --hash=sha256:bb"
        self.assertEqual(split_index_options(unchanged), ([], unchanged))

    def test_comment_on_a_continued_line_does_not_activate_an_option(self) -> None:
        for indent in ("", "  "):
            commented = f"--config-settings=a=b\\\n{indent}# -i https://a"
            with self.subTest(commented):
                self.assertEqual(split_index_options(commented), ([], commented))

        self.assertEqual(
            split_index_options("--pre \\\n# comment \\\n--no-index"),
            ([["--no-index"]], "--pre"),
        )

    def test_option_without_a_value_is_not_an_index_option(self) -> None:
        self.assertEqual(split_index_options("--index-url"), ([], "--index-url"))

    def test_options_are_merged_with_the_last_index_url_first(self) -> None:
        dependencies = [
            _dependency("a", "--extra-index-url https://x --index-url https://old"),
            _dependency("b", "--extra-index-url=https://x -f ./wheels"),
            _dependency("c", "--find-links ./wheels -i https://new"),
        ]

        self.assertEqual(
            collect_index_options(dependencies),
            [
                ["--index-url", "https://new"],
                ["--extra-index-url", "https://x"],
                ["--find-links", "./wheels"],
            ],
        )


class TestCondaIndexOptions(unittest.TestCase):
    def _manager(self, dependencies: list[dict[str, Any]]) -> CondaLikeEnvManager:
        with patch.object(CondaLikeEnvManager, "_get_exe", return_value="conda"):
            return CondaLikeEnvManager(_environment(dependencies), accelerator="cpu")

    def _install(
        self, dependencies: list[dict[str, Any]]
    ) -> tuple[list[str], list[str]]:
        """Return the pip command without the file name, and the requirements lines."""
        installs: list[tuple[list[str], list[str]]] = []

        def run_cmd(cmd: list[str]) -> str:
            if "pip" in cmd:
                lines = Path(cmd[-1]).read_text(encoding="utf-8").splitlines()
                installs.append((cmd[:-1], lines))
            return "{}"

        with patch("fnnx.envs.conda.run_cmd", side_effect=run_cmd):
            self._manager(dependencies).ensure()
        self.assertEqual(len(installs), 1)
        return installs[0]

    def test_index_options_are_on_their_own_lines_once(self) -> None:
        _, lines = self._install(
            [
                _dependency("torch==2.15.0", f"--extra-index-url {_CPU_INDEX}"),
                _dependency("torchvision", f"--extra-index-url={_CPU_INDEX}"),
                _dependency("numpy==2.1.2"),
            ]
        )

        self.assertEqual(
            lines,
            [
                f"--extra-index-url {_CPU_INDEX}",
                "torch==2.15.0",
                "torchvision",
                "numpy==2.1.2",
            ],
        )

    def test_hash_stays_on_the_requirement_line(self) -> None:
        command, lines = self._install(
            [_dependency("a==1", "--hash=sha256:aa -i https://a --hash=sha256:bb")]
        )

        self.assertEqual(
            lines, ["--index-url https://a", "a==1 --hash=sha256:aa --hash=sha256:bb"]
        )
        self.assertIn("--require-hashes", command)

    def test_index_option_value_is_quoted(self) -> None:
        _, lines = self._install([_dependency("a==1", "--find-links '/my wheels'")])

        self.assertEqual(lines, ["--find-links '/my wheels'", "a==1"])

    def test_comment_next_to_an_index_option_is_dropped(self) -> None:
        _, lines = self._install([_dependency("idna", "--no-index # comment")])

        self.assertEqual(lines, ["--no-index", "idna"])

    def test_continued_lines_give_one_requirement_line(self) -> None:
        hashes = "--hash=sha256:aa \\\n    --hash=sha256:bb"
        _, lines = self._install(
            [_dependency("a==1", f"{hashes} \\\n--no-index"), _dependency("b", hashes)]
        )

        self.assertEqual(
            lines,
            [
                "--no-index",
                "a==1 --hash=sha256:aa --hash=sha256:bb",
                "b --hash=sha256:aa \\",
                "    --hash=sha256:bb",
            ],
        )

    def test_trailing_backslash_does_not_join_the_next_requirement(self) -> None:
        _, lines = self._install(
            [_dependency("a==1", "--extra-index-url https://a \\"), _dependency("b==2")]
        )

        self.assertEqual(lines, ["--extra-index-url https://a", "a==1", "b==2"])

    def test_hashes_are_required_when_a_hash_is_glued_to_an_index_url(self) -> None:
        command, _ = self._install(
            [_dependency("a==1", "--extra-index-url https://a\\\n--hash=sha256:00")]
        )

        self.assertIn("--require-hashes", command)

    def test_malformed_quoting_leaves_the_requirement_line_unchanged(self) -> None:
        _, lines = self._install([_dependency("a==1", "--hash=sha256:aa 'b")])

        self.assertEqual(lines, ["a==1 --hash=sha256:aa 'b"])

    def test_options_of_unselected_dependencies_are_not_applied(self) -> None:
        _, lines = self._install(
            [
                _dependency("torch==2.15.0", "--extra-index-url https://cuda", "cuda"),
                _dependency("torch==2.15.0", accelerator="cpu"),
            ]
        )

        self.assertEqual(lines, ["torch==2.15.0"])

    def test_install_is_unchanged_without_extra_args(self) -> None:
        command, lines = self._install([_dependency("a==1"), _dependency("b==2")])

        self.assertEqual(lines, ["a==1", "b==2"])
        self.assertEqual(
            command[command.index("pip") :],
            ["pip", "install", "--disable-pip-version-check", "--no-input", "-r"],
        )

    def test_env_id_is_unchanged_without_index_options(self) -> None:
        dependencies = [
            _dependency("a==1"),
            _dependency("b==2", "--hash=sha256:bb"),
            _dependency("c==3", "--no-index", "cuda"),
        ]

        # The id that 0.1.0 gives; another value rebuilds the environments of users.
        self.assertEqual(
            self._manager(dependencies).env_id,
            "2289de1590f2286e46a1d8cc285220e16f73b8dab8eb92f580e140696288beef",
        )

    def test_env_id_is_unchanged_with_malformed_or_multiline_args(self) -> None:
        dependencies = [
            _dependency("a==1", "'unbalanced"),
            _dependency("b==2", "--hash=sha256:aa # it's"),
            _dependency("c==3", "--hash=sha256:aa \\\n    --hash=sha256:bb"),
        ]

        self.assertEqual(
            self._manager(dependencies).env_id,
            "1a4892d51e76a387b56ab8920e1da978792090cb7936fe5b822b90c625afb73d",
        )

    def test_env_id_changes_with_index_options(self) -> None:
        dependencies = [_dependency("torch==2.15.0", f"--extra-index-url {_CPU_INDEX}")]

        # The id that 0.1.0 gives to an environment with the wrong build.
        self.assertNotEqual(
            self._manager(dependencies).env_id,
            "c161aad96061ee6aa3f0fda7af6c299b92d5665116e442e36fd11943a93b8ee2",
        )


class TestUvIndexOptions(unittest.TestCase):
    def _command(
        self, dependencies: list[dict[str, Any]], env: dict[str, str] | None = None
    ) -> tuple[list[str], list[str]]:
        """Return the arguments before the Python command, and the warnings."""
        with (
            patch.object(UvEnvManager, "_get_uv_exe", return_value="uv"),
            patch.dict("os.environ", env or {}, clear=True),
            patch("fnnx.envs.uv.console.warn") as warn,
        ):
            manager = UvEnvManager(_environment(dependencies), accelerator="cpu")
        command = manager.python_cmd(["script.py"])
        self.assertEqual(command[-3:], ["python", "-u", "script.py"])
        return command[:-3], [call.args[0] for call in warn.call_args_list]

    def test_index_options_are_passed_once(self) -> None:
        command, warnings = self._command(
            [
                _dependency("torch==2.15.0", f"--extra-index-url={_CPU_INDEX}"),
                _dependency("torchvision", f"--extra-index-url {_CPU_INDEX}"),
                _dependency("numpy==2.1.2", "-f ./wheels --trusted-host a"),
            ]
        )

        self.assertEqual(
            command,
            [
                *_UV_PREFIX,
                *["--index-strategy", "unsafe-best-match"],
                *["--extra-index-url", _CPU_INDEX],
                *["--find-links", "./wheels"],
                *["--trusted-host", "a"],
                *["--with", "torch==2.15.0"],
                *["--with", "torchvision"],
                *["--with", "numpy==2.1.2"],
            ],
        )
        self.assertEqual(warnings, [])

    def test_options_of_unselected_dependencies_are_not_applied(self) -> None:
        command, warnings = self._command(
            [
                _dependency("torch", "--no-index --hash=sha256:aa", "cuda"),
                _dependency("torch", accelerator="cpu"),
            ]
        )

        self.assertEqual(command, [*_UV_PREFIX, "--with", "torch"])
        self.assertEqual(warnings, [])

    def test_other_arguments_are_ignored_with_a_warning(self) -> None:
        command, warnings = self._command(
            [_dependency("a==1", "--hash=sha256:aa --no-index --pre")]
        )

        self.assertNotIn("--pre", command)
        self.assertIn("--no-index", command)
        self.assertEqual(len(warnings), 1)
        self.assertIn("a==1: --hash, --pre.", warnings[0])

    def test_index_url_is_passed_as_the_default_index(self) -> None:
        command, _ = self._command([_dependency("a==1", "-i https://a/simple")])

        self.assertNotIn("--index-url", command)
        position = command.index("--default-index")
        self.assertEqual(command[position + 1], "https://a/simple")

    def test_extra_index_flag_keeps_the_variable_of_the_user(self) -> None:
        extra = {"UV_EXTRA_INDEX_URL": "https://user:secret@a"}
        index = {"UV_INDEX": "https://user:secret@b"}
        cases: list[tuple[dict[str, str], str, int]] = [
            ({}, "--extra-index-url", 0),
            (extra, "--index", 0),
            (extra | {"UV_INDEX": ""}, "--index", 0),
            (index, "--extra-index-url", 0),
            (extra | index, "--extra-index-url", 1),
        ]
        for env, flag, warning_count in cases:
            with self.subTest(env):
                command, warnings = self._command(
                    [_dependency("a==1", "--extra-index-url https://c")], env
                )

                strategy = ["--index-strategy", "unsafe-best-match"]
                self.assertEqual(
                    command,
                    [*_UV_PREFIX, *strategy, flag, "https://c", "--with", "a==1"],
                )
                self.assertEqual(len(warnings), warning_count)
                self.assertNotIn("secret", "".join(warnings))
                if warnings:
                    self.assertIn("ignores UV_EXTRA_INDEX_URL", warnings[0])

    def test_variables_of_the_user_do_not_matter_without_an_extra_index(self) -> None:
        _, warnings = self._command(
            [_dependency("a==1", "--no-index")],
            {"UV_EXTRA_INDEX_URL": "https://a", "UV_INDEX": "https://b"},
        )

        self.assertEqual(warnings, [])

    def test_environment_variables_are_not_expanded_with_a_warning(self) -> None:
        url = "https://${USER_1}:${TOKEN}@a/${lower}/simple"
        command, warnings = self._command(
            [_dependency("a==1", f"-i {url} --extra-index-url {url}")],
            env={"TOKEN": "secret"},
        )

        self.assertIn(url, command)
        self.assertEqual(len(warnings), 1)
        self.assertIn("a==1: USER_1, TOKEN.", warnings[0])
        self.assertNotIn("://", warnings[0])

    def test_malformed_quoting_is_ignored_with_a_warning(self) -> None:
        command, warnings = self._command([_dependency("a==1", "'unbalanced")])

        self.assertEqual(command, [*_UV_PREFIX, "--with", "a==1"])
        self.assertEqual(len(warnings), 1)

    def test_warnings_do_not_print_credentials(self) -> None:
        url = "https://user:secret@a/simple"
        for package, extra_pip_args in (
            ("a==1", f"--proxy {url}"),
            ("a==1", f"--proxy={url} --no-index"),
            ("a==1", f"-i{url} 'unbalanced"),
            (f"a @ {url}", "--pre"),
            (f"git+{url}", "--pre"),
            (f"git+{url}", "--find-links https://${TOKEN}@b"),
        ):
            with self.subTest(package=package, extra_pip_args=extra_pip_args):
                _, warnings = self._command([_dependency(package, extra_pip_args)])

                self.assertEqual(len(warnings), 1)
                self.assertNotIn("secret", warnings[0])
                self.assertNotIn("://", warnings[0])

    def test_command_is_unchanged_without_extra_args(self) -> None:
        command, warnings = self._command([_dependency("a==1"), _dependency("b==2")])

        self.assertEqual(command, [*_UV_PREFIX, "--with", "a==1", "--with", "b==2"])
        self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
