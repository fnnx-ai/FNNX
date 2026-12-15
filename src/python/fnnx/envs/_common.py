import os
import platform
import re
import shlex
import subprocess
from typing import Any

_VALUED_INDEX_OPTIONS = {
    "--index-url",
    "--extra-index-url",
    "--find-links",
    "--trusted-host",
}
_SHORT_INDEX_OPTIONS = {"-i": "--index-url", "-f": "--find-links"}
# The rules that pip applies to requirements files, in this order. A line that holds
# only a comment does not continue, and the first line follows the requirement.
_PIP_COMMENT_LINE = re.compile(r"(?<=\n)[ \t]*#.*")
_PIP_CONTINUATION = re.compile(r"\\+(?:\r?\n|\Z)")
_PIP_COMMENT = re.compile(r"(^|\s+)#.*$", re.MULTILINE)


def select_pip_deps(
    raw_deps: list[dict[str, Any]], accelerator: str | None
) -> list[dict[str, Any]]:
    sys_os = platform.system().lower()  # 'linux', 'darwin', 'windows'
    machine = platform.machine().lower()  # 'x86_64', 'arm64', ...
    accel = ("cpu" if accelerator is None else accelerator).lower()

    out: list[dict[str, Any]] = []
    for d in raw_deps:
        cond = d.get("condition") or {}
        ok = True
        if cond.get("os"):
            ok = ok and sys_os in [o.lower() for o in cond["os"]]
        if cond.get("platform"):
            ok = ok and machine in [p.lower() for p in cond["platform"]]
        if cond.get("accelerator"):
            ok = ok and accel in [a.lower() for a in cond["accelerator"]]
        if ok:
            out.append(
                {"package": d["package"], "extra_pip_args": d.get("extra_pip_args")}
            )
    return out


def _quote_pip_arg(arg: str) -> str:
    # pip takes a quoted word for part of the requirement unless it starts with "-".
    name, separator, value = arg.partition("=")
    return f"{name}=" + shlex.quote(value) if separator else shlex.quote(arg)


def split_index_options(extra_pip_args: str | None) -> tuple[list[list[str]], str]:
    """Return the index options in long form, and the other arguments as one string.

    A string without index options, or with malformed quoting, is returned unchanged.
    """
    raw = extra_pip_args or ""
    options: list[list[str]] = []
    rest: list[str] = []
    joined = _PIP_CONTINUATION.sub("", _PIP_COMMENT_LINE.sub("", raw))
    try:
        tokens = iter(shlex.split(_PIP_COMMENT.sub("", joined)))
    except ValueError:
        return [], raw
    for token in tokens:
        short = _SHORT_INDEX_OPTIONS.get(token[:2])
        if short:
            name, value = short, token[2:].removeprefix("=")
        else:
            name, _, value = token.partition("=")
        if name in _VALUED_INDEX_OPTIONS:
            value = value or next(tokens, "")

        if token == "--no-index":
            options.append([token])
        elif name in _VALUED_INDEX_OPTIONS and value:
            options.append([name, value])
        else:
            rest.append(token)
    if not options:
        return [], raw
    return options, " ".join(_quote_pip_arg(arg) for arg in rest)


def collect_index_options(deps: list[dict[str, Any]]) -> list[list[str]]:
    """Merge the index options of all dependencies, without duplicates.

    The last `--index-url` wins, as in pip, and comes first: in a requirements file
    it discards every `--extra-index-url` on the lines above it.
    """
    index_url: list[list[str]] = []
    others: list[list[str]] = []
    for dep in deps:
        for option in split_index_options(dep.get("extra_pip_args"))[0]:
            if option[0] == "--index-url":
                index_url = [option]
            elif option not in others:
                others.append(option)
    return index_url + others


def run_cmd(
    cmd: list[str], *, env: dict[str, str] | None = None, capture: bool = True
) -> str:
    if capture:
        proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Command failed: {' '.join(cmd)}\n"
                f"STDOUT:\n{proc.stdout}\n\nSTDERR:\n{proc.stderr}"
            )
        return proc.stdout
    else:
        proc = subprocess.run(cmd, env=env, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Command failed: {' '.join(cmd)}")
        return ""


def which(exe: str) -> str | None:
    for path in os.environ.get("PATH", "").split(os.pathsep):
        cand = os.path.join(path, exe)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None
