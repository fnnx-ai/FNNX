"""Fetch pinned ONNX fixture archives and read their data files in memory."""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
import tempfile
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import TypedDict
from urllib.parse import urlsplit
from urllib.request import urlopen


MANIFEST = Path(__file__).with_name("conformance") / "releases.json"
DATA = "onnx/backend/test/data/"


class Archive(TypedDict):
    url: str
    sha256: str


class Release(Archive, total=False):
    bare_opset: int
    generated_nodes: bool
    count: int
    ids_sha256: str
    failures: list[str]


def inventory(names: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()


def discover(version: str) -> Release:
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version):
        raise ValueError("Expected an ONNX version such as 1.23.2")
    with urlopen(f"https://pypi.org/pypi/onnx/{version}/json", timeout=60) as response:
        files = json.load(response)["urls"]
    wheels = [
        f
        for f in files
        if not f["yanked"]
        and f["packagetype"] == "bdist_wheel"
        and "manylinux" in f["filename"]
        and "x86_64" in f["filename"]
    ]
    if not wheels:
        raise ValueError(f"No ONNX Linux data wheel for {version}")
    wheel = min(wheels, key=lambda f: ("cp312" not in f["filename"], f["filename"]))
    return {"url": wheel["url"], "sha256": wheel["digests"]["sha256"]}


def fetch(release: Release, cache: Path, *, offline: bool) -> Path:
    url = urlsplit(release["url"])
    name = url.path.rsplit("/", 1)[-1]
    if (
        url.scheme != "https"
        or url.netloc != "files.pythonhosted.org"
        or not name.endswith((".whl", ".tar.gz"))
    ):
        raise ValueError(f"Invalid ONNX archive URL: {release['url']}")
    target = cache / name
    if (
        target.is_file()
        and hashlib.sha256(target.read_bytes()).hexdigest() == release["sha256"]
    ):
        return target
    if offline:
        raise ValueError(f"Missing or corrupt cached ONNX archive: {target}")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        staging = Path(directory) / name
        digest = hashlib.sha256()
        with (
            urlopen(release["url"], timeout=120) as response,
            staging.open("wb") as out,
        ):
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != release["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {name}")
        staging.replace(target)
    return target


def read_files(archive: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    prefix = (
        DATA
        if archive.suffix == ".whl"
        else archive.name.removesuffix(".tar.gz") + "/" + DATA
    )

    def wanted(path: str) -> bool:
        if not path.startswith(prefix) or not path.endswith(
            (".pb", ".onnx", "/data.json")
        ):
            return False
        if path[len(prefix) :] in files:
            raise ValueError(f"Duplicate fixture file: {path}")
        return True

    if archive.suffix == ".whl":
        with zipfile.ZipFile(archive) as wheel:
            for entry in wheel.infolist():
                if wanted(entry.filename):
                    files[entry.filename[len(prefix) :]] = wheel.read(entry)
    else:
        with tarfile.open(archive, "r:gz") as source:
            for member in source:
                if member.isfile() and wanted(member.name):
                    stream = source.extractfile(member)
                    if stream is None:
                        raise ValueError(f"Missing file: {member.name}")
                    with stream:
                        files[member.name[len(prefix) :]] = stream.read()
    if not files:
        raise ValueError(f"No ONNX backend test data in {archive.name}")
    return files
