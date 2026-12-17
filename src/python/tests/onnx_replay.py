"""Run a group of releases in the isolated ONNX environment selected by the CLI."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx  # type: ignore[import-not-found]
from onnx import ModelProto, NodeProto, TensorProto, TypeProto, helper, numpy_helper
from onnx.backend.test.loader import load_model_tests  # type: ignore[import-not-found]
from onnx.backend.test.runner import Runner  # type: ignore[import-not-found]

from fnnx.extras.compilers.c import CompileError, compile_onnx
from fnnx.extras.compilers.c.errors import HarnessError
from fnnx.extras.compilers.c.harness import _find_compiler
from onnx_archives import DATA, Release, inventory, read_files

GROUPS = {
    "node": "Node",
    "simple": "Simple",
    "pytorch-operator": "PyTorchOperator",
    "pytorch-converted": "PyTorchConverted",
    "real": "Real",
}
Values = Sequence[Any]
Dataset = tuple[Values, Values]


@dataclass
class Fixture:
    model: ModelProto
    datasets: list[Dataset]
    rtol: float = 1e-3
    atol: float = 1e-7
    light: bool = False


def _value(data: bytes, kind: TypeProto | None = None) -> Any:
    if kind and kind.HasField("sequence_type"):
        return numpy_helper.to_list(onnx.SequenceProto.FromString(data))
    if kind and kind.HasField("optional_type"):
        return numpy_helper.to_optional(onnx.OptionalProto.FromString(data))
    return numpy_helper.to_array(TensorProto.FromString(data))


def _bare_node(files: dict[str, bytes], opset: int) -> Fixture:
    node = NodeProto.FromString(files["node.pb"])
    inputs = []
    values: list[np.ndarray] = []
    for name in node.input:
        if name:
            value = _value(files[f"input_{len(values)}.pb"])
            values.append(value)
            dtype = helper.np_dtype_to_tensor_dtype(value.dtype)
            inputs.append(helper.make_tensor_value_info(name, dtype, value.shape))
    outputs = [helper.make_empty_tensor_value_info(n) for n in node.output if n]
    expected = [_value(files[f"output_{i}.pb"]) for i in range(len(outputs))]
    graph = helper.make_graph([node], "node", inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    return Fixture(model, [(values, expected)])


def decode(files: dict[str, bytes], bare_opset: int | None) -> Fixture:
    if "node.pb" in files and bare_opset:
        return _bare_node(files, bare_opset)
    metadata = json.loads(files.get("data.json", b"{}"))
    model = ModelProto.FromString(
        files["model.pb" if "model.pb" in files else "model.onnx"]
    )
    case = Fixture(model, [], metadata.get("rtol", 1e-3), metadata.get("atol", 1e-7))
    if "url" in metadata:
        case.light = True
        outputs = [
            _value(files[f"output_{i}.pb"]) for i in range(len(model.graph.output))
        ]
        case.datasets.append(([], outputs))
        return case

    constants = {i.name for i in model.graph.initializer}
    arguments = [i for i in model.graph.input if i.name not in constants]
    folders = {p.split("/")[0] for p in files if p.startswith("test_data_set")}
    if not folders:
        raise ValueError(f"No datasets for {model.graph.name}")
    for folder in sorted(folders):
        inputs = [
            _value(files[f"{folder}/input_{i}.pb"], arg.type)
            for i, arg in enumerate(arguments)
        ]
        outputs = [
            _value(files[f"{folder}/output_{i}.pb"], arg.type)
            for i, arg in enumerate(model.graph.output)
        ]
        case.datasets.append((inputs, outputs))
    return case


def _case_id(group: str, name: str) -> str:
    return f"OnnxBackend{GROUPS[group]}ModelTest::{name}_cpu"


def group_files(files: dict[str, bytes], *, early: bool) -> dict[str, dict[str, bytes]]:
    groups: dict[str, dict[str, bytes]] = {}
    light = any(path.startswith("light/") for path in files)
    for path, data in files.items():
        group, _, tail = path.partition("/")
        if group == "light" or (group == "real" and not light):
            continue
        if early:
            if path.endswith("/data.json"):
                continue
            folder, _, part = path.partition("/test_data_set")
            if part:
                name = "test_data_set" + part
            else:
                folder, _, name = path.rpartition("/")
            groups.setdefault(folder, {})[name] = data
            continue
        label, _, name = tail.partition("/")
        case = groups.setdefault(_case_id(group, label), {})
        case[name] = data
        if group == "real" and name == "data.json":
            url = json.loads(data)["url"]
            if not url.startswith(DATA + "light/"):
                raise ValueError(f"External model is not a bundled fixture: {url}")
            model = url[len(DATA) :]
            case["model.onnx"] = files[model]
            stem = model.removesuffix(".onnx")
            for key, value in files.items():
                if key.startswith(stem + "_output_"):
                    case[key[len(stem) + 1 :]] = value
    if not early:
        return groups
    cases = {}
    for folder, content in groups.items():
        models = content.keys() & {"node.pb", "model.pb", "model.onnx"}
        if len(models) != 1:
            raise ValueError(f"Expected one model in {folder}")
        cases[f"{folder}/{models.pop()}"] = content
    return cases


def _generated(version: str) -> Iterator[tuple[str, Fixture]]:
    if onnx.__version__ != version:
        raise ValueError(
            f"Cannot generate {version} node cases using ONNX {onnx.__version__}"
        )

    def normalize(values: Values) -> list[Any]:
        return [
            numpy_helper.to_array(v) if isinstance(v, TensorProto) else v
            for v in values
        ]

    with np.errstate(all="ignore"):
        nodes = load_model_tests(kind="node")
    for test in nodes:
        if test.model is None or not test.data_sets:
            raise ValueError(f"Missing generated data for {test.name}")
        sets: list[Dataset] = [(normalize(a), normalize(b)) for a, b in test.data_sets]
        yield (
            _case_id("node", test.name),
            Fixture(test.model, sets, test.rtol, test.atol),
        )


class _ReplayRng:
    """Supply reproducible draws without assuming ONNX used the same generator."""

    def __init__(self) -> None:
        self.stream = np.random.default_rng(0)

    def __call__(self, seed: float | None, index: int) -> float:
        if index == 0 and seed is not None:
            self.stream = np.random.default_rng(int(np.float32(seed).view(np.uint32)))
        return float(self.stream.random())


def _execute(case: Fixture) -> str:
    model = case.model
    constants = {i.name for i in model.graph.initializer}
    args = [i for i in model.graph.input if i.name not in constants]
    for inputs, expected in case.datasets:
        if case.light:
            inputs = [Runner.generate_dummy_data(arg) for arg in args]
        feeds = dict(zip((arg.name for arg in args), inputs, strict=True))
        sizes: dict[str, int] = {}
        for arg, value in zip(args, inputs, strict=True):
            kind = arg.type
            if kind.HasField("optional_type"):
                kind = kind.optional_type.elem_type
            if not isinstance(value, np.ndarray) or not kind.tensor_type.HasField(
                "shape"
            ):
                continue
            if len(kind.tensor_type.shape.dim) != value.ndim:
                return f"Rank mismatch for input {arg.name}"
            for dim, size in zip(kind.tensor_type.shape.dim, value.shape, strict=True):
                key = dim.dim_param
                if key and sizes.setdefault(key, size) != size:
                    return f"Conflicting input sizes for {key}"
        with tempfile.TemporaryDirectory() as output:
            try:
                compiled = compile_onnx(model, output, dim_bindings=sizes).load()
                if compiled.report["entrypoint"].get("requires_rng"):
                    result = compiled.run(feeds, rng=_ReplayRng())
                else:
                    result = compiled.run(feeds)
            except (CompileError, HarnessError) as exc:
                return f"{type(exc).__name__}: {exc}"[:600]
            actual = [result[o.name] for o in model.graph.output]
            try:
                Runner.assert_similar_outputs(
                    expected, actual, rtol=case.rtol, atol=case.atol
                )
            except (AssertionError, TypeError) as exc:
                return f"{type(exc).__name__}: {exc}"[:600]
    return ""


def _fingerprint(files: dict[str, bytes], bare_opset: int | None) -> bytes:
    # Reuse a run only for identical graph, operands, answers and tolerances.
    key = hashlib.sha256(str(bare_opset).encode())
    for name, data in sorted(files.items()):
        key.update(name.encode() + b"\0")
        key.update(hashlib.sha256(data).digest())
    return key.digest()


def run_release(
    pool: ProcessPoolExecutor,
    completed: dict[bytes, Future[dict[str, str]]],
    version: str,
    release: Release,
    archive: Path,
) -> dict[str, dict[str, str]]:
    bare = release.get("bare_opset")
    files = group_files(read_files(archive), early=bool(bare))
    generated: dict[str, Fixture] = {}
    if release.get("generated_nodes"):
        for name, fixture in _generated(version):
            if name in generated or name in files:
                raise ValueError(f"Duplicate generated case {name}")
            generated[name] = fixture
        if not generated:
            raise ValueError(f"No node cases generated for {version}")
    names = set(files) | set(generated)
    if not names:
        raise ValueError(f"Invalid case inventory for {version}")
    if "count" in release and (
        len(names) != release["count"] or inventory(names) != release["ids_sha256"]
    ):
        raise ValueError(
            f"Unexpected case inventory for ONNX {version} ({len(names)} cases)"
        )
    jobs: dict[str, Future[dict[str, str]]] = {}
    for name in sorted(names):
        if name in generated:
            jobs[name] = pool.submit(_result, generated[name])
        else:
            data = files[name]
            digest = _fingerprint(data, bare)
            if digest not in completed:
                completed[digest] = pool.submit(_archived_result, data, bare)
            jobs[name] = completed[digest]
    return {name: job.result() for name, job in jobs.items()}


def _archived_result(files: dict[str, bytes], bare: int | None) -> dict[str, str]:
    try:
        case = decode(files, bare)
    except (UnicodeDecodeError, TypeError) as exc:
        # Some official outputs contain invalid strings or an undefined dtype.
        data = files["model.pb" if "model.pb" in files else "model.onnx"]
        return _imports(ModelProto.FromString(data)) | {
            "error": f"Invalid fixture: {exc}"
        }
    return _result(case, bare="node.pb" in files)


def _imports(model: ModelProto) -> dict[str, str]:
    imports = {i.domain: str(i.version) for i in model.opset_import}
    implicit = "1" if model.ir_version in (1, 2) and not imports else ""
    return {
        "standard_import": imports.get("", imports.get("ai.onnx", implicit)),
        "ml_import": imports.get("ai.onnx.ml", ""),
        "source": "implicit" if implicit else "explicit",
    }


def _result(case: Fixture, *, bare: bool = False) -> dict[str, str]:
    row = _imports(case.model)
    if bare:
        row["source"] = "bare"
    row["error"] = _execute(case)
    return row


def main() -> None:
    jobs, config, output = sys.argv[1:]
    _find_compiler(None)
    completed: dict[bytes, Future[dict[str, str]]] = {}
    with ProcessPoolExecutor(max_workers=int(jobs)) as pool:
        for version, (entry, archive) in json.loads(Path(config).read_text()).items():
            print(f"ONNX {version}: running CPU cases", flush=True)
            rows = run_release(pool, completed, version, entry, Path(archive))
            (Path(output) / f"{version}.json").write_text(json.dumps(rows))
            print(
                f"  {sum(not r['error'] for r in rows.values())}/{len(rows)} passed",
                flush=True,
            )


if __name__ == "__main__":
    main()
