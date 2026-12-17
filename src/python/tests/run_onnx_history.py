# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = []
# ///
"""Replay pinned ONNX CPU suites with FNNX Cgen and detect lost passes."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from onnx_archives import MANIFEST, Release, discover, fetch, inventory, read_files

ENGINE = "1.23.2"
HERE = Path(__file__).resolve().parent


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "A probe writes a candidate manifest for review. To include it in future runs, "
            f"replace {MANIFEST} with the reviewed candidate."
        ),
    )
    select = parser.add_mutually_exclusive_group()
    select.add_argument(
        "--release",
        action="append",
        metavar="VERSION",
        help="Repeat to select specific releases. Defaults to all pinned releases.",
    )
    select.add_argument(
        "--probe",
        metavar="VERSION",
        help="Benchmark a new ONNX release from PyPI without updating the checked-in baseline.",
    )
    select.add_argument(
        "--list",
        action="store_true",
        help="Show the pinned releases and baseline scores.",
    )
    cache = (
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fnnx" / "onnx"
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("FNNX_ONNX_ARCHIVES", cache)),
        help="Verified archive cache. Defaults to FNNX_ONNX_ARCHIVES or the user cache.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use only cached archives and uv packages.",
    )
    parser.add_argument(
        "--fetch-only",
        action="store_true",
        help="Download and verify the selected archives without compiling.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Maximum concurrent C compilations.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="CSV report directory (default .cache/onnx-history, with a version subdirectory for probes).",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.probe and (args.offline or args.fetch_only):
        parser.error("--probe requires network access and a full run")
    if args.output is None:
        args.output = Path(".cache/onnx-history") / (args.probe or "")
    return args


def replay(
    releases: dict[str, Release],
    archives: dict[str, Path],
    directory: Path,
    jobs: int,
    offline: bool,
) -> None:
    groups: dict[str, dict[str, tuple[Release, str]]] = {}
    for version, entry in releases.items():
        # Modern releases generate node fixtures with their own Python package.
        engine = version if entry.get("generated_nodes") else ENGINE
        groups.setdefault(engine, {})[version] = (entry, str(archives[version]))
    for engine, selected in groups.items():
        config = directory / "input.json"
        config.write_text(json.dumps(selected))
        command = ["uv", "run", "--no-project", "--python", "3.12"]
        if offline:
            command.append("--offline")
        for dependency in (
            f"onnx=={engine}",
            "numpy==2.5.5",
            "ml-dtypes==0.7.0",
            "protobuf==7.37.0",
        ):
            command.extend(["--with", dependency])
        env = dict(
            os.environ,
            PYTHONPATH=str(HERE.parent),
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
        )
        subprocess.run(
            [
                *command,
                "python",
                str(HERE / "onnx_replay.py"),
                str(jobs),
                str(config),
                str(directory),
            ],
            env=env,
            check=True,
        )


def classify(
    entry: Release, rows: dict[str, dict[str, str]]
) -> tuple[set[str], set[str]]:
    expected = set(entry["failures"])
    if (
        len(rows) != entry["count"]
        or inventory(rows) != entry["ids_sha256"]
        or not expected <= rows.keys()
        or len(expected) != len(entry["failures"])
    ):
        raise ValueError("Invalid baseline or changed case inventory")
    failed = {name for name, row in rows.items() if row["error"]}
    return failed - expected, expected - failed


def _write_imports(
    output: Path, by_import: dict[tuple[str, int], Counter[str]]
) -> None:
    for domain in ("ai.onnx", "ai.onnx.ml"):
        highest = max((v for d, v in by_import if d == domain), default=0)
        for version in range(1, highest + 1):
            by_import.setdefault((domain, version), Counter())
    with (output / "by_import.csv").open("w", newline="", encoding="utf-8") as imports:
        writer = csv.writer(imports)
        writer.writerow(["domain", "opset", "cases", "passed", "failed"])
        for (domain, opset), counts in sorted(by_import.items()):
            writer.writerow(
                [
                    domain,
                    opset or "no_standard_import",
                    sum(counts.values()),
                    counts["passed"],
                    counts["failed"],
                ]
            )


def report(
    releases: dict[str, Release], directory: Path, output: Path, *, probe: bool
) -> int:
    output.mkdir(parents=True, exist_ok=True)
    lost = 0
    by_import: dict[tuple[str, int], Counter[str]] = {}
    with (
        (output / "summary.csv").open("w", newline="", encoding="utf-8") as summary,
        (output / "cases.csv").open("w", newline="", encoding="utf-8") as cases,
    ):
        totals = csv.writer(summary)
        totals.writerow(
            ["release", "cases", "passed", "failed", "pass_pct", "gained", "lost"]
        )
        detail = csv.writer(cases)
        detail.writerow(
            [
                "release",
                "case_id",
                "standard_import",
                "ml_import",
                "source",
                "status",
                "change",
                "error",
            ]
        )
        for version, entry in releases.items():
            rows = json.loads((directory / f"{version}.json").read_text())
            failures = sorted(name for name, row in rows.items() if row["error"])
            if probe:
                if len(failures) == len(rows):
                    raise ValueError(
                        f"No passing cases for ONNX {version}. Check the toolchain before pinning."
                    )
                entry["count"] = len(rows)
                entry["ids_sha256"] = inventory(rows)
                entry["failures"] = failures
            regressions, gains = classify(entry, rows)
            lost += len(regressions)
            passed = len(rows) - len(failures)
            totals.writerow(
                [
                    version,
                    len(rows),
                    passed,
                    len(failures),
                    round(100 * passed / len(rows), 2),
                    len(gains),
                    len(regressions),
                ]
            )
            for name, row in sorted(rows.items()):
                status = "failed" if row["error"] else "passed"
                change = "new" if probe else "unchanged"
                if name in regressions or name in gains:
                    change = "lost" if name in regressions else "gained"
                    print(f"{version} {change}: {name}")
                detail.writerow(
                    [
                        version,
                        name,
                        row["standard_import"],
                        row["ml_import"],
                        row["source"],
                        status,
                        change,
                        row["error"],
                    ]
                )
                standard = ("ai.onnx", int(row["standard_import"] or 0))
                by_import.setdefault(standard, Counter())[status] += 1
                if row["ml_import"]:
                    ml = ("ai.onnx.ml", int(row["ml_import"]))
                    by_import.setdefault(ml, Counter())[status] += 1
    _write_imports(output, by_import)
    if not probe:
        print(f"{lost} regressions. Reports in {output}")
    return int(bool(lost))


def main() -> int:
    args = arguments()
    manifest: dict[str, Release] = json.loads(MANIFEST.read_text())
    if args.list:
        for version, entry in manifest.items():
            count = entry["count"]
            print(f"{version:10} {count - len(entry['failures'])}/{count}")
        return 0
    if args.probe:
        if args.probe in manifest:
            raise ValueError("Already pinned. Use --release instead.")
        selected = {args.probe: discover(args.probe)}
    else:
        unknown = set(args.release or []) - manifest.keys()
        if unknown:
            raise ValueError(
                f"Unknown releases: {sorted(unknown)}. Use --list or --probe."
            )
        selected = {v: manifest[v] for v in (args.release or manifest)}
    archives = {}
    for version, entry in selected.items():
        archives[version] = fetch(entry, args.cache_dir, offline=args.offline)
        print(f"Verified ONNX {version}", flush=True)
    if args.fetch_only:
        return 0
    if args.probe:
        files = read_files(archives[args.probe])
        if not any(path.startswith("node/") for path in files):
            selected[args.probe]["generated_nodes"] = True
    with tempfile.TemporaryDirectory() as work:
        replay(selected, archives, Path(work), args.jobs, args.offline)
        result = report(selected, Path(work), args.output, probe=bool(args.probe))
    if args.probe:
        candidate = args.output / "candidate.json"
        candidate.write_text(json.dumps(manifest | selected, indent=2) + "\n")
        print(f"Review {candidate} before replacing {MANIFEST}")
    return result


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"ONNX history: {exc}")
