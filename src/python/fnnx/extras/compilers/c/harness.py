"""Building a compiled artifact into a shared library and driving it from Python.

This is tooling around the artifact, not part of it: nothing here influences the generated
C. It needs numpy and a system C compiler, and nothing else — in particular not `onnx`,
so an artifact can be exercised wherever it was copied to.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from fnnx.extras.compilers.c.errors import HarnessError

if find_spec("numpy") is None:
    # ModuleNotFoundError rather than a bare ImportError so that callers (and
    # `pytest.importorskip`) can tell a missing optional dependency from a broken one.
    raise ModuleNotFoundError(
        "The FNNX C load-and-run harness requires numpy. "
        'Install it with `pip install "fnnx[standard]"`.',
        name="numpy",
    )

import numpy  # noqa: E402

from fnnx.extras.compilers.c.map_view import pack_map  # noqa: E402
from fnnx.extras.compilers.c.sequence_view import (
    SequenceBuffer,
    SequencePart,
    aligned_input,
    size_sequence,
    unpack_buffer,
    pack_sequence,
    unpack_sequence,
)  # noqa: E402
from fnnx.extras.compilers.c.string_view import (  # noqa: E402
    StringBuffer,
    StringView,
    pack_strings,
    unpack_strings,
)

# The artifact's build contract: what the generated header must compile cleanly under.
STRICT_FLAGS = ("-std=c99", "-Wall", "-Wextra", "-Werror", "-Werror=vla")
SHARED_FLAGS = ("-fPIC", "-shared")

COMPILER_CANDIDATES = ("cc", "gcc", "clang")

_REQUIRED_REPORT_FIELDS = ("prefix", "header", "entrypoint")


def load_compiled(
    path: str | os.PathLike[str], *, compiler: str | None = None
) -> CompiledModel:
    """Build a compiled artifact into a shared library and bind its entrypoints.

    `path` is the emitted header or its compile report, which sits beside it; the report is
    what drives the binding. `compiler` overrides the detected system C compiler.
    """
    report_path = _resolve_report_path(Path(path))
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise HarnessError(
            f"Could not read the compile report `{report_path}`: {error}"
        ) from error
    missing = [field for field in _REQUIRED_REPORT_FIELDS if field not in report]
    if missing:
        raise HarnessError(
            f"The compile report `{report_path}` is missing the "
            f"{', '.join(f'`{field}`' for field in missing)} field(s); it does not "
            "describe an artifact of this compiler."
        )

    build_dir = Path(tempfile.mkdtemp(prefix="fnnx_c_harness_"))
    try:
        library_path = _build_shared_library(
            report_path.parent, report, build_dir, compiler=compiler
        )
        model = CompiledModel(report, library_path)
    except BaseException:
        _discard(build_dir)
        raise
    weakref.finalize(model, _discard, build_dir)
    return model


_Uniform = ctypes.CFUNCTYPE(
    ctypes.c_double, ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t
)


class _Rng(ctypes.Structure):
    _fields_ = [("state", ctypes.c_void_p), ("uniform", _Uniform)]


def _bind_rng(
    draw: Callable[[float | None, int], float] | None, errors: list[BaseException]
) -> _Rng:
    if not callable(draw):
        raise HarnessError(
            "Sampling requires a caller-provided rng(seed, index) callback."
        )

    def uniform(
        state: int | None, seed: ctypes._Pointer[ctypes.c_float], index: int
    ) -> float:
        try:
            return float(draw(seed[0] if seed else None, index))
        except BaseException as exc:
            # Exceptions cannot cross the ctypes callback boundary. NaN stops the kernel.
            errors.append(exc)
            return math.nan

    return _Rng(None, _Uniform(uniform))


@dataclass(frozen=True)
class _Workspace:
    size: int
    alignment: int

    def allocate(self) -> ctypes.Array[ctypes.c_char]:
        storage = numpy.empty(self.size + self.alignment - 1, dtype=numpy.uint8)
        offset = -storage.ctypes.data % self.alignment
        # The aligned view owns a reference to the original allocation.
        return (ctypes.c_char * self.size).from_buffer(storage.data, offset)


class _MappedLibrary:
    """Own the mapping across calls without keeping it alive in ctypes cycles."""

    def __init__(self, path: Path) -> None:
        self.__native = ctypes.CDLL(str(path))
        self.__release = _release_on_collection(self, self.__native._handle)

    def workspace(self, prefix: str, required: bool) -> _Workspace | None:
        try:
            size, alignment = (ctypes.c_size_t * 2).in_dll(
                self.__native, f"{prefix}_harness_workspace_layout"
            )
        except ValueError:
            if required:
                raise HarnessError(
                    "The compile report requires a workspace but the library "
                    "does not export its layout."
                ) from None
            return None
        if not required:
            raise HarnessError(
                "The header requires a workspace but the compile report omits it."
            )
        if not size or not alignment or size + alignment - 1 > sys.maxsize:
            raise HarnessError("Invalid compiled workspace size or alignment.")
        return _Workspace(size, alignment)

    def bind(
        self, symbol: str, dimensions: int, pointers: int, borrows: bool
    ) -> Callable[..., int]:
        function = getattr(self.__native, symbol)
        function.restype = ctypes.c_int
        function.argtypes = [ctypes.c_int32] * dimensions + [ctypes.c_void_p] * pointers

        def call(*parameters: Any, _copy_views: bool = False) -> int:
            # Raw calls can leave borrowed views in the caller's output buffers.
            if borrows and not _copy_views:
                self.expose()
            return int(getattr(self.__native, symbol)(*parameters))

        return call

    def expose(self) -> ctypes.CDLL:
        # Raw ABI users can retain pointers into the library without retaining
        # their owner. Keep this explicit escape hatch mapped for process life.
        if self.__release is not None:
            self.__release.detach()
        return self.__native


def _release_on_collection(
    library: _MappedLibrary,
    handle: int,
) -> weakref.finalize[[], _MappedLibrary] | None:
    # CPython keeps an OS loader reference after a CDLL dies. Unlinking
    # the file alone therefore retains each compiled model's weights.
    if (
        sys.implementation.name != "cpython"
        or not sys.platform.startswith("linux")
        or hasattr(ctypes.CDLL, "close")
        or hasattr(ctypes.CDLL, "__del__")
    ):
        return None
    try:
        close = ctypes.CDLL(None)["dlclose"]
    except (AttributeError, OSError):
        return None
    close.argtypes = [ctypes.c_void_p]
    close.restype = ctypes.c_int
    owner = weakref.ref(library)

    def release() -> None:
        # Live handles may still be called by other shutdown hooks.
        if owner() is None:
            close(handle)

    return weakref.finalize(library, release)


@dataclass(frozen=True)
class TensorSpec:
    """One tensor of an entrypoint's signature, as the compile report describes it.

    `shape` is the buffer's capacity. Where the artifact has runtime dimensions, `axes`
    says how each extent follows from them — `(None, size)` for a fixed axis, and
    `(dimension, factor)` for one that scales — so the shape a particular call works at is
    `shape_at`.
    """

    name: str
    dtype: numpy.dtype
    shape: tuple[int, ...]
    axes: tuple[tuple[str | None, int], ...] = ()
    length_axis: int | None = None
    sequence_parts: int | None = None
    sequence_buffer: bool = False
    sequence_singleton: bool = False
    string_parts: int = 1
    string_buffer: bool = False
    nullable: bool = False
    sequence_axis: int | None = None
    sequence_keepdims: bool = True
    sequence_length_count: int | None = None
    map_key: numpy.dtype | None = None

    @property
    def length_count(self) -> int:
        if self.sequence_length_count is not None:
            return self.sequence_length_count
        if self.sequence_axis is not None:
            return self.shape[self.sequence_axis] + 1
        return int(self.length_axis is not None)

    def shape_at(self, dims: Mapping[str, int]) -> tuple[int, ...]:
        if not self.axes:
            return self.shape
        return tuple(
            size if dim is None else size * dims[dim] for dim, size in self.axes
        )


@dataclass(frozen=True)
class RuntimeDimSpec:
    """A dimension the caller sizes per call, and the maximum it was compiled for."""

    name: str
    maximum: int


class CompiledModel:
    """A compiled artifact, built into a shared library and bound through ctypes.

    Each run or node invocation owns its workspace. Legacy artifacts with
    shared scratch storage still require one in-flight call per model.
    """

    def __init__(self, report: Mapping[str, Any], library_path: Path) -> None:
        self.report = dict(report)
        self.library_path = library_path
        try:
            self._mapping = _MappedLibrary(library_path)
        except OSError as error:
            raise HarnessError(
                f"Could not load the built shared library `{library_path}`: {error}"
            ) from error
        self._workspace = self._mapping.workspace(
            report["prefix"], "workspace" in report
        )
        self._dims = tuple(
            RuntimeDimSpec(str(dim["name"]), int(dim["max"]))
            for dim in report.get("runtime_dims", ())
        )
        self._entry = self._bind(report["entrypoint"], "The compiled model")
        self._nodes = {
            str(node["id"]): self._bind(node, f"Node `{node['id']}`")
            for node in report.get("nodes", ())
        }

    @property
    def workspace_bytes(self) -> int:
        return self._workspace.size if self._workspace else 0

    @property
    def workspace_alignment(self) -> int:
        return self._workspace.alignment if self._workspace else 1

    def allocate_workspace(self) -> ctypes.Array[ctypes.c_char]:
        """Allocate the last argument for raw calls. Keep it alive through view use."""
        if self._workspace is None:
            raise HarnessError("Legacy artifacts have no workspace argument.")
        return self._workspace.allocate()

    @property
    def inputs(self) -> tuple[TensorSpec, ...]:
        return self._entry.inputs

    @property
    def outputs(self) -> tuple[TensorSpec, ...]:
        return self._entry.outputs

    @property
    def node_ids(self) -> tuple[str, ...]:
        return tuple(self._nodes)

    @property
    def runtime_dims(self) -> tuple[RuntimeDimSpec, ...]:
        return self._dims

    def run(
        self,
        inputs: Mapping[str, Any] | None = None,
        *,
        dims: Mapping[str, int] | None = None,
        **named: Any,
    ) -> dict[str, Any]:
        """Run the whole graph on named numpy arrays, returning its named outputs.

        Inputs may be passed as a mapping — tensor names need not be Python identifiers —
        or as keyword arguments, and are validated against the compiled shapes and dtypes
        before the C entrypoint is called. `dims` gives the size of each runtime dimension
        for this call. One left out is read off the inputs that scale with it.

        Sampling graphs require an `rng(seed, index)` keyword callback returning
        a uniform draw in [0, 1). The optional ONNX seed is None when absent.
        The draw index restarts for each operator invocation. Pass a tensor
        named `rng` in the input mapping when supplying this callback.
        """
        return self._entry.run(inputs, named, dims or {})

    def run_node(
        self,
        node_id: str,
        inputs: Mapping[str, Any] | None = None,
        *,
        dims: Mapping[str, int] | None = None,
        **named: Any,
    ) -> dict[str, numpy.ndarray]:
        """Run a single node's entrypoint, by the node id the compile report lists."""
        entry = self._nodes.get(str(node_id))
        if entry is None:
            available = ", ".join(f"`{name}`" for name in self._nodes) or "none"
            raise HarnessError(
                f"The compiled artifact exposes no entrypoint for node `{node_id}`; "
                f"it exposes: {available}."
            )
        return entry.run(inputs, named, dims or {})

    @property
    def _library(self) -> ctypes.CDLL:
        return self._mapping.expose()

    def _bind(self, description: Mapping[str, Any], label: str) -> _Entrypoint:
        symbol = description["symbol"]
        inputs = _tensor_specs(description["inputs"])
        outputs = _tensor_specs(description["outputs"])
        requires_rng = description.get("requires_rng", False)
        pointers = (
            len(inputs)
            + int(requires_rng)
            + len(outputs)
            + sum(spec.length_count > 0 for spec in outputs)
            + sum(spec.string_buffer for spec in outputs)
            + int(self._workspace is not None)
        )
        borrows = any(
            spec.dtype.hasobject or spec.sequence_parts is not None for spec in outputs
        )
        try:
            function = self._mapping.bind(symbol, len(self._dims), pointers, borrows)
        except AttributeError:
            raise HarnessError(
                f"The shared library built from `{self.report['header']}` exports no "
                f"symbol `{symbol}`, which the compile report names as an entrypoint."
            ) from None
        return _Entrypoint(
            label,
            symbol,
            inputs,
            outputs,
            function,
            self._dims,
            self._workspace,
            requires_rng,
        )


@dataclass
class _Entrypoint:
    """A bound C entrypoint: the tensors it takes and the callable behind its symbol."""

    label: str
    symbol: str
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    call: Callable[..., int]
    dims: tuple[RuntimeDimSpec, ...] = ()
    workspace: _Workspace | None = None
    requires_rng: bool = False

    def run(
        self,
        inputs: Mapping[str, Any] | None,
        named: dict[str, Any],
        dims: Mapping[str, int],
    ) -> dict[str, Any]:
        errors: list[BaseException] = []
        rng = _bind_rng(named.pop("rng", None), errors) if self.requires_rng else None
        values = _merge_inputs(inputs, named)
        self._check_names(values)
        sizes = self._resolve_dims(values, dims)
        owners: list[Any] = []
        arguments = tuple(
            self._input_buffer(spec, values.get(spec.name), sizes, owners)
            for spec in self.inputs
        )
        results = {spec.name: _output_buffer(spec, sizes) for spec in self.outputs}
        lengths = {
            spec.name: (ctypes.c_size_t * spec.length_count)()
            for spec in self.outputs
            if spec.length_count
        }
        buffers = (*arguments, *results.values())
        storage = [StringBuffer() for spec in self.outputs if spec.string_buffer]
        workspace = (self.workspace.allocate(),) if self.workspace else ()
        parameters = (
            *[sizes[dim.name] for dim in self.dims],
            *[None if buffer is None else buffer.ctypes.data for buffer in buffers],
            *[ctypes.byref(length) for length in lengths.values()],
            *[ctypes.byref(item) for item in storage],
            *((ctypes.byref(rng),) if rng is not None else ()),
            *workspace,
        )

        def invoke() -> int:
            status = self.call(*parameters, _copy_views=True)
            if errors:
                raise errors[0]
            return status

        status = invoke()
        if storage:
            if status != 0:
                raise HarnessError(
                    f"{self.label}: invalid ASCII input or output shape for StringNormalizer."
                )
            for item in storage:
                payload = ctypes.create_string_buffer(max(1, item.required))
                owners.append(payload)
                item.data = ctypes.addressof(payload)
                item.capacity = item.required
            status = invoke()
        mapped = [spec for spec in self.outputs if spec.sequence_buffer]
        if not status and mapped:
            for spec in mapped:
                size_sequence(results[spec.name], spec.dtype, owners)
            status = invoke()
        if status != 0:
            raise HarnessError(
                f"{self.label}: `{self.symbol}` returned status {status}."
            )
        for spec in self.outputs:
            if spec.length_axis is None:
                continue
            data = results[spec.name]
            shape = list(data.shape)
            length = lengths[spec.name][0]
            if length > shape[spec.length_axis]:
                raise HarnessError(
                    f"{self.label}: output `{spec.name}` exceeds its capacity."
                )
            shape[spec.length_axis] = length
            results[spec.name] = data.reshape(-1)[: math.prod(shape)].reshape(shape)
        outputs: dict[str, numpy.ndarray | list[numpy.ndarray] | None] = {}
        for spec in self.outputs:
            data = results[spec.name]
            if spec.sequence_buffer:
                outputs[spec.name] = unpack_buffer(data, spec.dtype)
                continue
            if spec.sequence_parts is not None:
                outputs[spec.name] = unpack_sequence(data, spec.dtype)
                continue
            if spec.dtype.hasobject:
                data = unpack_strings(data)
            outputs[spec.name] = (
                _sequence_items(spec, data, lengths[spec.name])
                if spec.sequence_axis is not None
                else data
            )
        return outputs

    def _check_names(self, values: Mapping[str, Any]) -> None:
        expected = {spec.name for spec in self.inputs}
        missing = sorted(
            spec.name
            for spec in self.inputs
            if not spec.nullable and spec.name not in values
        )
        unexpected = sorted(set(values) - expected)
        if missing or unexpected:
            details = []
            if missing:
                details.append(f"missing {_quoted(missing)}")
            if unexpected:
                details.append(f"unexpected {_quoted(unexpected)}")
            raise HarnessError(
                f"{self.label}: {' and '.join(details)}; it takes "
                f"{_quoted(spec.name for spec in self.inputs) or 'no inputs'}."
            )

    def _resolve_dims(
        self, values: Mapping[str, Any], given: Mapping[str, int]
    ) -> dict[str, int]:
        """The size of every runtime dimension for this call, stated or read off the inputs."""
        unknown = sorted(set(given) - {dim.name for dim in self.dims})
        if unknown:
            named = _quoted(dim.name for dim in self.dims) or "none"
            raise HarnessError(
                f"{self.label}: {_quoted(unknown)} is not a runtime dimension of this "
                f"artifact; it has {named}."
            )
        sizes = {}
        for dim in self.dims:
            size = given.get(dim.name)
            if size is None:
                size = self._infer_dim(dim, values)
            if not isinstance(size, (int, numpy.integer)) or isinstance(size, bool):
                raise HarnessError(
                    f"{self.label}: runtime dimension `{dim.name}` needs an integer "
                    f"size, got {size!r}."
                )
            if not 1 <= size <= dim.maximum:
                raise HarnessError(
                    f"{self.label}: runtime dimension `{dim.name}` is {size}, outside "
                    f"the [1, {dim.maximum}] the artifact was compiled for."
                )
            sizes[dim.name] = int(size)
        return sizes

    def _infer_dim(self, dim: RuntimeDimSpec, values: Mapping[str, Any]) -> int:
        for spec in self.inputs:
            if spec.nullable and values.get(spec.name) is None:
                continue
            for axis, (name, factor) in enumerate(spec.axes):
                if name != dim.name:
                    continue
                extent = _input_array(spec, values[spec.name]).shape
                if axis >= len(extent):
                    continue
                size, remainder = divmod(extent[axis], factor)
                if remainder:
                    raise HarnessError(
                        f"{self.label}: input `{spec.name}` is {extent[axis]} long on "
                        f"axis {axis}, which is not {factor} times a size of runtime "
                        f"dimension `{dim.name}`."
                    )
                return int(size)
        raise HarnessError(
            f"{self.label}: no input's shape depends on runtime dimension "
            f"`{dim.name}`, so its size has to be passed as `dims={{'{dim.name}': ...}}`."
        )

    def _input_buffer(
        self, spec: TensorSpec, value: Any, dims: Mapping[str, int], owners: list[Any]
    ) -> numpy.ndarray | None:
        if spec.nullable and value is None:
            return None
        if spec.map_key is not None:
            return pack_map(value, spec.map_key, spec.dtype, owners)
        if spec.sequence_parts is not None:
            return pack_sequence(
                spec.name,
                [value] if spec.sequence_singleton else value,
                spec.dtype,
                owners,
            )
        array = _input_array(spec, value)
        if array.dtype != spec.dtype:
            raise HarnessError(
                f"{self.label}: input `{spec.name}` has dtype `{array.dtype}`, but the "
                f"artifact was compiled for `{spec.dtype}`."
            )
        expected = spec.shape_at(dims)
        if array.shape != expected:
            raise HarnessError(
                f"{self.label}: input `{spec.name}` has shape {array.shape}, but the "
                f"artifact was compiled for {expected}."
            )
        if spec.dtype.hasobject:
            return pack_strings(array, owners)
        return aligned_input(array)


def _output_buffer(spec: TensorSpec, dims: Mapping[str, int]) -> numpy.ndarray:
    shape = spec.shape_at(dims)
    if spec.sequence_buffer:
        return numpy.zeros(shape, dtype=SequenceBuffer)
    if spec.sequence_parts is not None:
        return numpy.zeros(shape, dtype=SequencePart)
    if spec.dtype.hasobject:
        return numpy.zeros((*shape, spec.string_parts), dtype=StringView)
    return numpy.empty(shape, dtype=spec.dtype)


def _input_array(spec: TensorSpec, value: Any) -> numpy.ndarray:
    return (
        numpy.asarray(value, dtype=object)
        if spec.dtype.hasobject
        else numpy.asarray(value)
    )


def _sequence_items(
    spec: TensorSpec, data: numpy.ndarray, lengths: ctypes.Array[ctypes.c_size_t]
) -> list[numpy.ndarray]:
    axis = spec.sequence_axis
    assert axis is not None
    count = lengths[0]
    widths = lengths[1 : count + 1]
    if (
        count >= spec.length_count
        or sum(widths) != spec.shape[axis]
        or (not spec.sequence_keepdims and any(width != 1 for width in widths))
    ):
        raise HarnessError(f"Invalid sequence widths for output `{spec.name}`.")
    flat = data.reshape(-1)
    items = []
    offset = 0
    for width in widths:
        shape = list(spec.shape)
        shape[axis] = width
        if not spec.sequence_keepdims:
            del shape[axis]
        end = offset + math.prod(shape)
        items.append(flat[offset:end].reshape(shape))
        offset = end
    return items


def _numpy_dtype(name: str) -> numpy.dtype[Any]:
    try:
        return numpy.dtype(name)
    except TypeError:
        # Imported by ONNX during export, but an artifact can be loaded standalone.
        if find_spec("ml_dtypes") is not None:
            import_module("ml_dtypes")
            return numpy.dtype(name)
        raise HarnessError(
            f"Unknown numpy dtype `{name}`. Reduced precision artifacts require ml_dtypes."
        ) from None


def _tensor_specs(
    descriptions: Sequence[Mapping[str, Any]],
) -> tuple[TensorSpec, ...]:
    return tuple(
        TensorSpec(
            name=description["name"],
            dtype=_numpy_dtype(description["dtype"]),
            map_key=_numpy_dtype(description["map_key"])
            if "map_key" in description
            else None,
            shape=tuple(description["shape"]),
            axes=_axes(description.get("runtime_shape")),
            length_axis=description.get("length_axis"),
            nullable=description.get("nullable", False),
            sequence_axis=description.get("sequence_axis"),
            sequence_keepdims=description.get("sequence_keepdims", True),
            sequence_length_count=description.get("length_count"),
            sequence_parts=description.get("sequence_parts"),
            sequence_buffer=description.get("sequence_buffer", False),
            sequence_singleton=description.get("sequence_singleton", False),
            string_parts=description.get("string_parts", 1),
            string_buffer="string_buffer_parameter" in description,
        )
        for description in descriptions
    )


def _axes(
    runtime_shape: Sequence[Any] | None,
) -> tuple[tuple[str | None, int], ...]:
    if not runtime_shape:
        return ()
    return tuple(
        (None, int(axis))
        if isinstance(axis, int)
        else (str(axis["dim"]), int(axis["coefficient"]))
        for axis in runtime_shape
    )


def _merge_inputs(
    mapping: Mapping[str, Any] | None, named: dict[str, Any]
) -> dict[str, Any]:
    values = dict(mapping) if mapping is not None else {}
    duplicates = sorted(set(values) & set(named))
    if duplicates:
        raise HarnessError(
            f"Input(s) {_quoted(duplicates)} were given both in the mapping and as "
            "keyword arguments."
        )
    values.update(named)
    return values


def _resolve_report_path(path: Path) -> Path:
    if path.suffix == ".json":
        report = path
    elif path.suffix == ".h":
        report = path.with_name(f"{path.stem}_report.json")
    else:
        raise HarnessError(
            f"`{path}` is neither a generated header (`.h`) nor a compile report "
            "(`.json`); pass one of the two files a compilation emitted."
        )
    if not report.is_file():
        raise HarnessError(f"Compile report not found: `{report}`.")
    return report


def _build_shared_library(
    artifact_dir: Path,
    report: Mapping[str, Any],
    build_dir: Path,
    *,
    compiler: str | None,
) -> Path:
    header = artifact_dir / report["header"]
    if not header.is_file():
        raise HarnessError(
            f"The header `{header}` the compile report names is missing."
        )
    unit = build_dir / "implementation.c"
    prefix = report["prefix"]
    upper = prefix.upper()
    unit.write_text(
        f"#define {upper}_IMPLEMENTATION\n"
        f'#include "{header.name}"\n'
        f"#if defined({upper}_WORKSPACE_BYTES) || defined({upper}_WORKSPACE_ALIGNMENT)\n"
        f"const size_t {prefix}_harness_workspace_layout[2] = {{\n"
        f"    {upper}_WORKSPACE_BYTES, {upper}_WORKSPACE_ALIGNMENT\n"
        "};\n"
        "#endif\n",
        encoding="utf-8",
    )
    library = build_dir / f"{report['prefix']}.so"
    command = [
        _find_compiler(compiler),
        *STRICT_FLAGS,
        *SHARED_FLAGS,
        f"-I{artifact_dir}",
        str(unit),
        "-o",
        str(library),
        "-lm",
    ]
    try:
        process = subprocess.run(command, capture_output=True, text=True)
    except OSError as error:
        raise HarnessError(
            f"Could not run the C compiler `{command[0]}`: {error}"
        ) from error
    if process.returncode != 0:
        raise HarnessError(
            f"Building `{header.name}` as a shared library failed "
            f"(`{' '.join(command)}`):\n{process.stderr.strip()}"
        )
    return library


def _find_compiler(requested: str | None) -> str:
    if requested is not None:
        if shutil.which(requested) is None:
            raise HarnessError(f"The requested C compiler `{requested}` was not found.")
        return requested
    candidates = [os.environ.get("CC"), *COMPILER_CANDIDATES]
    for candidate in candidates:
        if candidate and shutil.which(candidate):
            return candidate
    raise HarnessError(
        "No system C compiler was found; the load-and-run harness needs one of "
        f"{', '.join(COMPILER_CANDIDATES)} on PATH, the `CC` environment variable set, "
        "or the `compiler` argument."
    )


def _discard(directory: Path) -> None:
    shutil.rmtree(directory, ignore_errors=True)


def _quoted(names: Iterable[str]) -> str:
    return ", ".join(f"`{name}`" for name in names)
