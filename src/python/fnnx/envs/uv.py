import os
import re
from typing import Any

from fnnx.envs._common import collect_index_options
from fnnx.envs._common import run_cmd
from fnnx.envs._common import select_pip_deps
from fnnx.envs._common import split_index_options
from fnnx.console import console
from fnnx.utils import get_python_version
from fnnx.envs._common import which
from fnnx.envs.base import BaseEnvManager


def _extra_index_flag() -> str:
    """Return the flag that keeps the extra indexes of the user's uv variables.

    In uv a flag replaces the value of its own variable, where pip merges the two.
    """
    if not os.environ.get("UV_EXTRA_INDEX_URL"):
        return "--extra-index-url"
    if not os.environ.get("UV_INDEX"):
        return "--index"
    console.warn(
        "UvEnvManager ignores UV_EXTRA_INDEX_URL: the environment declares an extra "
        "index, and UV_INDEX is also set. Move all indexes to UV_INDEX to keep them."
    )
    return "--extra-index-url"


class UvEnvManager(BaseEnvManager):
    """
    Ephemeral uv-based environment manager.
    """

    def __init__(
        self, env_spec: dict[str, Any], accelerator: str | None = None
    ) -> None:
        self.env_spec = env_spec
        self.accelerator = ("cpu" if accelerator is None else accelerator).lower()

        build_deps: list[str] = list(env_spec.get("build_dependencies", []))
        if len(build_deps) > 0:
            console.warn("UvEnvManager does not support build dependencies. Ignoring.")
        self.python_version = (
            env_spec["python_version"]
            if "python_version" in env_spec
            else get_python_version(micro=False)
        )
        deps: list[dict[str, Any]] = list(env_spec.get("dependencies", []))
        if not deps:
            # Not `standard`: the resolved fnnx may predate that name.
            deps.append({"package": "fnnx[core]"})

        self.selected_pip_deps = select_pip_deps(deps, self.accelerator)

        self._uv_exe = self._get_uv_exe()
        self._env_dir: str | None = None
        self._cmd_prefix = [
            self._uv_exe,
            "run",
            "--no-project",
            "--isolated",
            "--python",
            self.python_version,
        ]
        index_options = collect_index_options(self.selected_pip_deps)
        if index_options:
            # pip takes the best version from all indexes; uv by default stops at the
            # first index that has the package.
            self._cmd_prefix.extend(["--index-strategy", "unsafe-best-match"])
        # UV_DEFAULT_INDEX takes precedence over --index-url.
        uv_flags = {"--index-url": "--default-index"}
        if any(name == "--extra-index-url" for name, *_ in index_options):
            uv_flags["--extra-index-url"] = _extra_index_flag()
        for name, *value in index_options:
            self._cmd_prefix.extend([uv_flags.get(name, name), *value])
        for dep in self.selected_pip_deps:
            self._warn_about_pip_args(dep)
            self._cmd_prefix.extend(["--with", dep["package"]])

    def _warn_about_pip_args(self, dep: dict[str, Any]) -> None:
        # URLs can hold credentials, so only names are printed.
        package = dep["package"].partition("@")[0].strip()
        if "://" in package:
            package = "a URL dependency"
        options, ignored = split_index_options(dep["extra_pip_args"])
        if ignored:
            names = re.findall(r"(?<!\S)(?:--[a-zA-Z][\w-]*|-[a-zA-Z])", ignored)
            console.warn(
                f"UvEnvManager does not support these extra_pip_args of {package}: "
                f"{', '.join(names) or 'unrecognized text'}. Ignoring."
            )
        index_values = " ".join(value for _, *values in options for value in values)
        variables = re.findall(r"\$\{([A-Z0-9_]+)\}", index_values)
        if variables:
            console.warn(
                "UvEnvManager does not expand environment variables in the index "
                f"options of {package}: {', '.join(dict.fromkeys(variables))}."
            )

    def _get_uv_exe(self) -> str:
        exe = os.environ.get("FNNX_UV_EXE") or which("uv")
        if not exe:
            raise RuntimeError(
                "uv executable not found. Install uv or set FNNX_UV_EXE."
            )
        return exe

    def ensure(self):
        """Pre-warm the uv environment cache by running a no-op command."""
        console.info("Preparing uv environment with dependencies...")
        warmup_cmd = self._cmd_prefix + [
            "python",
            "-c",
            "import sys; sys.exit(0)",
        ]

        try:
            run_cmd(warmup_cmd, capture=False)
            console.info("Environment ready.")
        except RuntimeError:
            console.error("Failed to prepare uv environment.")
            raise

    def python_cmd(self, argv: list[str]) -> list[str]:
        deps = []
        for dep in self.selected_pip_deps:
            deps.extend(["--with", dep["package"]])

        return self._cmd_prefix + [
            "python",
            "-u",
            *argv,
        ]
