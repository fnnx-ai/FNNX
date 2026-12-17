import tarfile
import io
from typing import Any, Type, Callable
from fnnx.onnx_map import map_dtype, map_schema, parse_map_dtype
from fnnx.ops.onnx import SUPPORTED_OPSET_DOMAINS
from fnnx.variants.pyfunc import PyFunc
import json
from dataclasses import dataclass
from dataclasses import asdict as dataclass_asdict
import inspect
import os
import sys
from pathlib import PurePath

from pydantic import BaseModel as PydanticBaseModel

from fnnx import __version__ as fnnx_version
from fnnx.artifact import SPEC_VERSION

from fnnx.extras.pydantic_models.manifest import Manifest, NDJSON, JSON, Var
from fnnx.extras.pydantic_models.op_instances import OpIO
from fnnx.extras.pydantic_models.ops.onnx import ONNX_v1, ONNXAttributes, Opset
from fnnx.extras.pydantic_models.variants.pipeline import PipelineNode, PipelineVariant
from fnnx.extras.pydantic_models.variants.pyfunc import PyFuncVariant
from fnnx.extras.pydantic_models.envs import PipCondition, PipDependency, Python3_CondaPip


def asdict(obj):
    if isinstance(obj, PydanticBaseModel):
        return obj.model_dump()
    return dataclass_asdict(obj)


def asjson(obj):
    if isinstance(obj, PydanticBaseModel):
        return obj.model_dump_json(indent=4)
    return json.dumps(asdict(obj), indent=4)


def _manifest_json(manifest: Manifest) -> str:
    # These fields are left out when unset instead of written as null, so that a manifest
    # without them has the same entries as one from before spec 0.2.0.
    def unset(entry: PydanticBaseModel) -> set[str]:
        added = {"annotations", "default_value", "description"}
        return {name for name in added if getattr(entry, name, "") is None}

    exclude: dict[str, Any] = {
        field: {i: unset(entry) for i, entry in enumerate(getattr(manifest, field))}
        for field in ("inputs", "outputs", "dynamic_attributes", "env_vars")
    }
    if manifest.annotations is None:
        exclude["annotations"] = True
    return manifest.model_dump_json(indent=4, exclude=exclude)


PYTHON_VERSION = (
    f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
)


@dataclass
class PyFuncSpec:
    filepath: str
    class_name: str


class BaseBuilder:
    """The manifest identity, interface, dtypes and environment that every artifact
    builder shares. Subclasses add the variant's own files in `save`."""

    def __init__(
        self,
        model_name: str | None = None,
        model_version: str | None = None,
        model_description: str | None = None,
        python_version: str | None = None,
    ) -> None:
        self._inputs: list[NDJSON | JSON] = []
        self._outputs: list[NDJSON | JSON] = []
        self._dynamic_attributes: list[Var] = []
        self._env_vars: list[Var] = []

        self._producer_name: str = "fnnx.ai"
        self._producer_version: str = fnnx_version
        self._producer_tags: list[str] = []
        self._annotations: dict[str, str] | None = None

        self._extra_dtypes: dict[str, Any] = {}

        self._name = model_name
        self._version = model_version
        self._description = model_description

        self._build_dependencies: list[str] = []
        self._rt_dependencies: list[PipDependency] = []

        self._python_version = python_version

    def add_input(self, input_spec: NDJSON | JSON) -> None:
        if not isinstance(input_spec, (NDJSON, JSON)):
            raise TypeError("input_spec must be NDJSON or JSON instance")
        if input_spec.name in [x.name for x in self._inputs]:
            raise ValueError(f"input with name {input_spec.name} already exists")
        if (
            input_spec.dtype.startswith("ext::")
            and input_spec.dtype not in self._extra_dtypes
        ):
            raise ValueError(f"extra dtype with name {input_spec.dtype} not defined")
        self._inputs.append(input_spec)

    def add_output(self, output_spec: NDJSON | JSON) -> None:
        if not isinstance(output_spec, (NDJSON, JSON)):
            raise TypeError("output_spec must be NDJSON or JSON instance")
        self._outputs.append(output_spec)

    def add_env_var(self, env_var: Var) -> None:
        if not isinstance(env_var, Var):
            raise TypeError("env_var must be Var instance")
        if env_var.name in [x.name for x in self._env_vars]:
            raise ValueError(f"env_var with name {env_var.name} already exists")
        self._env_vars.append(env_var)

    def define_dtype(
        self, name: str, dtype: Type[PydanticBaseModel] | dict
    ) -> None:
        if not name.startswith("ext::"):
            raise ValueError("dtype name must start with 'ext::'")
        if isinstance(dtype, dict):
            self._extra_dtypes[name] = dtype
        else:
            self._extra_dtypes[name] = dtype.model_json_schema()

    def set_producer_info(
        self,
        name: str,
        version: str,
        tags: list[str] | None = None,
        annotations: dict[str, str] | None = None,
    ) -> None:
        self._producer_name = name
        self._producer_version = version
        self._producer_tags = tags or []
        self._annotations = annotations

    def add_default_build_dependencies(self) -> None:
        import subprocess
        import re

        def get_version(
            command: str, idx: int = 0, regex: str = r"^\d+(\.\d+)*([a-zA-Z]+\d*)?$"
        ) -> str:
            try:
                result = subprocess.run(
                    command,
                    shell=True,
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                output = result.stdout.strip()

                version_parts = output.split()
                version = version_parts[idx]
                if not version or not re.match(regex, version):
                    raise ValueError(f"Invalid version format: ```{version}```")
                return version
            except (subprocess.CalledProcessError, IndexError, ValueError) as e:
                print(f"Error retrieving version for '{command}': {e}")
                return "unknown"

        try:
            pip_version = get_version("pip --version", 1)
            self.add_build_dependency(f"pip=={pip_version}")
        except Exception as e:
            print(f"Error adding pip version to build dependencies: {e}")

        try:
            setuptools_version = get_version(
                "pip show setuptools | grep Version | awk '{print $2}'"
            )
            self.add_build_dependency(f"setuptools=={setuptools_version}")
        except Exception as e:
            print(f"Error adding setuptools version to build dependencies: {e}")

        try:
            wheel_version = get_version(
                "pip show wheel | grep Version | awk '{print $2}'"
            )
            self.add_build_dependency(f"wheel=={wheel_version}")
        except Exception as e:
            print(f"Error adding wheel version to build dependencies: {e}")

    def add_build_dependency(self, dep: str) -> None:
        self._build_dependencies.append(dep)

    def add_runtime_dependency(
        self,
        dep: str,
        *,
        extra_pip_args: str | None = None,
        accelerator: list[str] | None = None,
        os: list[str] | None = None,
        platform: list[str] | None = None,
    ) -> None:
        condition = None
        if any(values is not None for values in (accelerator, os, platform)):
            condition = PipCondition(accelerator=accelerator, os=os, platform=platform)
        self._rt_dependencies.append(
            PipDependency(
                package=dep, extra_pip_args=extra_pip_args, condition=condition
            )
        )

    def add_fnnx_runtime_dependency(self, core: bool = False) -> None:
        import fnnx

        fnnx_version = fnnx.__version__
        dependency_name = "fnnx[core]" if core else "fnnx"
        self.add_runtime_dependency(f"{dependency_name}=={fnnx_version}")

    def _make_env(self):
        python_version = self._python_version or PYTHON_VERSION
        return {
            "python3::conda_pip": asdict(
                Python3_CondaPip(
                    python_version=python_version,
                    build_dependencies=self._build_dependencies,
                    dependencies=self._rt_dependencies,
                )
            )
        }

    def _make_manifest(self, variant: str) -> Manifest:
        return Manifest(
            variant=variant,
            spec_version=SPEC_VERSION,
            producer_name=self._producer_name,
            producer_version=self._producer_version,
            producer_tags=self._producer_tags,
            annotations=self._annotations,
            inputs=self._inputs,
            outputs=self._outputs,
            dynamic_attributes=self._dynamic_attributes,
            env_vars=self._env_vars,
            name=self._name,
            version=self._version,
            description=self._description,
        )


class PyfuncBuilder(BaseBuilder):
    def __init__(
        self,
        pyfunc: Type[PyFunc] | PyFuncSpec,
        model_name: str | None = None,
        model_version: str | None = None,
        model_description: str | None = None,
        create_meta_callback: Callable | None = None,
        python_version: str | None = None,
    ) -> None:
        super().__init__(model_name, model_version, model_description, python_version)

        self._extra_modules: list[str] = []
        self._extra_files: list[tuple[str, str]] = []
        self._extra_values: dict | None = None

        self.create_meta_callback = create_meta_callback

        if isinstance(pyfunc, PyFuncSpec):
            self.pyfunc_name = pyfunc.class_name
            pyfunc_file = pyfunc.filepath
        elif issubclass(pyfunc, PyFunc):
            self.pyfunc_name = pyfunc.__name__
            pyfunc_file = inspect.getfile(pyfunc)
        else:
            raise TypeError(
                "Pyfunc must be a subclass of PyFunc or an instance of PyFuncSpec"
            )

        with open(pyfunc_file) as f:
            self.pyfunc_content = f.read()

    def add_dynamic_attribute(self, dynamic_attribute: Var) -> None:
        if not isinstance(dynamic_attribute, Var):
            raise TypeError("dynamic_attribute must be Var instance")
        if dynamic_attribute.name in [x.name for x in self._dynamic_attributes]:
            raise ValueError(
                f"dynamic_attribute with name {dynamic_attribute.name} already exists"
            )
        self._dynamic_attributes.append(dynamic_attribute)

    def set_extra_values(self, values: dict) -> None:
        self._extra_values = values.copy()

    def add_module(self, module_path: str) -> None:
        module_name = module_path.split("/")[-1]
        if module_name in [x.split("/")[-1] for x in self._extra_modules]:
            raise ValueError(f"module with name {module_name} already exists")
        self._extra_modules.append(module_path)

    def add_file(self, file_path: str, target_path: str) -> None:
        if target_path in [x[1] for x in self._extra_files]:
            raise ValueError(f"file with name {target_path} already exists")
        self._extra_files.append((file_path, target_path))

    def save(self, path: str) -> None:
        manifest = self._make_manifest("pyfunc")

        f = File(path)
        f.create_file("manifest.json", _manifest_json(manifest))
        f.create_file("dtypes.json", json.dumps(self._extra_dtypes))
        f.create_file("env.json", json.dumps(self._make_env()))
        f.create_file("variant_artifacts/__pyfunc__.py", self.pyfunc_content)
        f.create_file(
            "variant_config.json",
            asjson(
                PyFuncVariant(
                    pyfunc_classname=self.pyfunc_name, extra_values=self._extra_values
                )
            ),
        )
        f.create_file("ops.json", "[]")
        f.make_artifacts_folders()
        if self.create_meta_callback:
            self.create_meta_callback(f)
        else:
            f.create_file("meta.json", "[]")

        for module in self._extra_modules:
            f.copy(
                module,
                f"variant_artifacts/extra_modules/{module.split('/')[-1]}",
                should_exclude_pycache=True,
            )

        for file_path, target_path in self._extra_files:
            f.copy(file_path, f"variant_artifacts/extra_files/{target_path}")

        try:
            pass
        except Exception as e:
            raise e
        finally:
            f.close()


ONNX_OP_INSTANCE_ID = "model"

# Keyed by the `TensorProto.DataType` name, so that the table needs no `onnx` import.
_ONNX_ELEMENT_DTYPES = {
    "FLOAT": "Array[float32]",
    "DOUBLE": "Array[float64]",
    "INT32": "Array[int32]",
    "INT64": "Array[int64]",
    "BOOL": "Array[bool]",
    "STRING": "Array[string]",
}


@dataclass(frozen=True)
class _GraphValue:
    name: str
    type_name: str
    dtype: str | None  # None when no FNNX dtype represents the graph type
    shape: list[int | str] | None  # None when the graph leaves the rank open


@dataclass(frozen=True)
class _OnnxModelInfo:
    attributes: ONNXAttributes
    # onnxruntime, and so the FNNX runtime, feeds only graph inputs without an
    # initializer.
    inputs: list[_GraphValue]
    initializer_inputs: list[str]
    outputs: list[_GraphValue]
    external_data: list[str]


def _read_onnx_model(model_path: str) -> _OnnxModelInfo:
    try:
        import onnx  # type: ignore[import-not-found]
    except ImportError as error:
        raise ImportError(
            "Building an ONNX artifact requires the `onnx` package: pip install onnx"
        ) from error

    model = onnx.load(model_path, load_external_data=False)
    # An empty file parses as an empty model.
    if not model.graph.output:
        raise ValueError(f"`{model_path}` holds no ONNX graph with an output")
    external_data = _external_data_locations(model, os.path.dirname(model_path))
    initializers = {tensor.name for tensor in model.graph.initializer}
    return _OnnxModelInfo(
        attributes=ONNXAttributes(
            opsets=_opsets(model),
            has_external_data=bool(external_data),
            onnx_ir_version=model.ir_version,
        ),
        inputs=[
            _graph_value(value, onnx.TensorProto, map_input=True)
            for value in model.graph.input
            if value.name not in initializers
        ],
        initializer_inputs=[
            value.name for value in model.graph.input if value.name in initializers
        ],
        outputs=[_graph_value(value, onnx.TensorProto) for value in model.graph.output],
        external_data=external_data,
    )


def _opsets(model: Any) -> list[Opset]:
    opsets = [
        Opset(domain=opset.domain or "ai.onnx", version=opset.version)
        for opset in model.opset_import
    ]
    for opset in opsets:
        if opset.domain not in SUPPORTED_OPSET_DOMAINS:
            raise ValueError(
                f"The model imports opset domain `{opset.domain}`, which the FNNX "
                f"runtime does not support; supported: {sorted(SUPPORTED_OPSET_DOMAINS)}"
            )
    return opsets


def _external_data_locations(model: Any, model_dir: str) -> list[str]:
    """The distinct files the model's tensors reference, relative to the model's
    directory and with `/` separators, as the archive stores them."""
    from onnx.external_data_helper import (  # type: ignore[import-not-found]
        _get_all_tensors,
        uses_external_data,
    )

    locations: list[str] = []
    for tensor in _get_all_tensors(model):
        if not uses_external_data(tensor):
            continue
        reference = next(
            (entry.value for entry in tensor.external_data if entry.key == "location"),
            "",
        )
        location = PurePath(reference)
        if location.is_absolute() or ".." in location.parts:
            raise ValueError(
                f"Tensor `{tensor.name}` references external data at `{reference}`, "
                "which is not a path inside the model's directory"
            )
        if not os.path.isfile(os.path.join(model_dir, location)):
            raise FileNotFoundError(
                f"Tensor `{tensor.name}` references external data at `{reference}`, "
                f"which does not exist in `{model_dir or '.'}`"
            )
        if location.as_posix() not in locations:
            locations.append(location.as_posix())
    return locations


def _graph_value(
    value: Any, tensor_proto: Any, *, map_input: bool = False
) -> _GraphValue:
    kind = value.type.WhichOneof("value")
    if map_input and kind == "map_type":
        mapping = value.type.map_type
        scalar = mapping.value_type.tensor_type
        if mapping.value_type.HasField("tensor_type") and not scalar.shape.dim:
            names = {
                tensor_proto.STRING: "string",
                tensor_proto.INT64: "int64",
                tensor_proto.FLOAT: "float32",
                tensor_proto.DOUBLE: "float64",
            }
            key = names.get(mapping.key_type, "")
            item = names.get(scalar.elem_type, "")
            dtype = map_dtype(key, item)
            if dtype is not None:
                return _GraphValue(value.name, f"map({key}, {item})", dtype, [1])
    if kind != "tensor_type":
        return _GraphValue(value.name, str(kind), None, None)
    tensor_type = value.type.tensor_type
    element = tensor_proto.DataType.Name(tensor_type.elem_type)
    shape: list[int | str] | None = None
    if tensor_type.HasField("shape"):
        shape = [
            dim.dim_value if dim.HasField("dim_value") else dim.dim_param or "?"
            for dim in tensor_type.shape.dim
        ]
    return _GraphValue(
        value.name, f"tensor({element})", _ONNX_ELEMENT_DTYPES.get(element), shape
    )


def _check_against_graph(spec: NDJSON, graph_value: _GraphValue, role: str) -> None:
    subject = f"{role} `{spec.name}` (graph {role} `{graph_value.name}`)"
    if graph_value.dtype is None:
        raise ValueError(
            f"{subject} has type {graph_value.type_name}, which no FNNX dtype represents"
        )
    if spec.dtype != graph_value.dtype:
        raise ValueError(
            f"{subject} is declared as {spec.dtype}, but the graph has "
            f"{graph_value.type_name}, that is {graph_value.dtype}"
        )
    if graph_value.shape is None:
        return
    if len(spec.shape) != len(graph_value.shape):
        raise ValueError(
            f"{subject} is declared with rank {len(spec.shape)}, but the graph has "
            f"rank {len(graph_value.shape)}"
        )
    for axis, (declared, graph_dim) in enumerate(zip(spec.shape, graph_value.shape)):
        if isinstance(declared, int) and declared != graph_dim:
            graph_extent = (
                f"the symbolic `{graph_dim}`"
                if isinstance(graph_dim, str)
                else graph_dim
            )
            raise ValueError(
                f"{subject} declares axis {axis} as {declared}, but the graph has "
                f"{graph_extent}; declare a symbolic axis as a string"
            )


class OnnxBuilder(BaseBuilder):
    """Builds a `pipeline` artifact whose single node runs one ONNX model (`ONNX_v1`).

    Inputs and outputs bind to the graph by position: the n-th `add_input` call
    declares the n-th graph input that has no initializer. Each declaration is
    checked against the graph when it is added, and `save` checks that every graph
    input and output is declared.
    """

    def __init__(
        self,
        model_path: str,
        model_name: str | None = None,
        model_version: str | None = None,
        model_description: str | None = None,
        python_version: str | None = None,
    ) -> None:
        super().__init__(model_name, model_version, model_description, python_version)
        self._model_path = model_path
        self._model = _read_onnx_model(model_path)

    def add_map_input(self, name: str) -> None:
        """Bind the next graph input as one object with parallel keys and values."""
        position = len(self._inputs)
        if position >= len(self._model.inputs):
            raise ValueError(f"No remaining ONNX graph input for `{name}`")
        dtype = self._model.inputs[position].dtype
        if dtype is None or parse_map_dtype(dtype) is None:
            raise ValueError(
                f"Graph input {position} is not a supported scalar ONNX map"
            )
        self.add_input(NDJSON(name=name, content_type="NDJSON", dtype=dtype, shape=[1]))

    def add_input(self, input_spec: NDJSON | JSON) -> None:
        if isinstance(input_spec, NDJSON) and input_spec.name in (
            self._model.initializer_inputs
        ):
            raise ValueError(
                f"input `{input_spec.name}` names a graph input that has an "
                "initializer; the runtime feeds only the graph inputs without one: "
                f"{[value.name for value in self._model.inputs]}"
            )
        self._check_binding(input_spec, "input", self._inputs, self._model.inputs)
        mapping = parse_map_dtype(input_spec.dtype)
        if mapping is not None:
            if not isinstance(input_spec, NDJSON) or input_spec.shape != [1]:
                raise ValueError("An ONNX map input must have shape [1]")
            name = input_spec.dtype[12:-1]
            schema = map_schema(*mapping)
            if name in self._extra_dtypes and self._extra_dtypes[name] != schema:
                raise ValueError(f"Conflicting dtype definition for `{name}`")
            self.define_dtype(name, schema)
        super().add_input(input_spec)

    def add_output(self, output_spec: NDJSON | JSON) -> None:
        self._check_binding(output_spec, "output", self._outputs, self._model.outputs)
        super().add_output(output_spec)

    def _check_binding(
        self,
        spec: NDJSON | JSON,
        role: str,
        declared: list[NDJSON | JSON],
        graph_values: list[_GraphValue],
    ) -> None:
        if isinstance(spec, JSON):
            raise ValueError(
                f"{role} `{spec.name}` uses the JSON content type, which a pipeline "
                "artifact does not allow; declare it as NDJSON"
            )
        if not isinstance(spec, NDJSON):
            raise TypeError(f"{role}_spec must be NDJSON instance")
        if spec.name in [x.name for x in self._inputs + self._outputs]:
            raise ValueError(f"the name `{spec.name}` is already declared")
        position = len(declared)
        if position >= len(graph_values):
            raise ValueError(
                f"{role} `{spec.name}` would be {role} number {position + 1}, but the "
                f"model has {len(graph_values)} graph {role}(s)"
            )
        graph_names = [value.name for value in graph_values]
        if spec.name in graph_names and graph_names.index(spec.name) != position:
            raise ValueError(
                f"{role} `{spec.name}` is declared at position {position}, but the "
                f"graph has it at position {graph_names.index(spec.name)}; {role}s "
                f"bind by position, in the graph's order: {graph_names}"
            )
        _check_against_graph(spec, graph_values[position], role)

    def _check_all_bound(self) -> None:
        for role, declared, graph_values in (
            ("input", self._inputs, self._model.inputs),
            ("output", self._outputs, self._model.outputs),
        ):
            if len(declared) < len(graph_values):
                missing = [value.name for value in graph_values[len(declared) :]]
                raise ValueError(
                    f"The model has {len(graph_values)} graph {role}(s), but "
                    f"{len(declared)} are declared; undeclared: {missing}"
                )

    def _make_op_instance(self) -> ONNX_v1:
        return ONNX_v1(
            id=ONNX_OP_INSTANCE_ID,
            op="ONNX_v1",
            inputs=[_op_io(spec) for spec in self._inputs],
            outputs=[_op_io(spec) for spec in self._outputs],
            attributes=self._model.attributes,
            dynamic_attributes={},
        )

    def save(self, path: str) -> None:
        self._check_all_bound()
        node = PipelineNode(
            op_instance_id=ONNX_OP_INSTANCE_ID,
            inputs=[spec.name for spec in self._inputs],
            outputs=[spec.name for spec in self._outputs],
            extra_dynattrs={},
        )
        op_instance = self._make_op_instance().model_dump(exclude_none=True)
        op_dir = f"ops_artifacts/{ONNX_OP_INSTANCE_ID}"
        model_dir = os.path.dirname(self._model_path)
        sources = {f"{op_dir}/model.onnx": self._model_path}
        for location in self._model.external_data:
            member = f"{op_dir}/{location}"
            if member in sources:
                raise ValueError(
                    f"External data `{location}` has the name of the model in the "
                    "artifact; store it under another name"
                )
            sources[member] = os.path.join(model_dir, location)
        for source in sources.values():
            if os.path.exists(path) and os.path.samefile(path, source):
                raise ValueError(f"Saving to `{path}` would overwrite the model's file")

        f = File(path)
        try:
            f.create_file(
                "manifest.json", _manifest_json(self._make_manifest("pipeline"))
            )
            f.create_file("ops.json", json.dumps([op_instance], indent=4))
            f.create_file("variant_config.json", asjson(PipelineVariant(nodes=[node])))
            f.create_file("dtypes.json", json.dumps(self._extra_dtypes))
            f.create_file("env.json", json.dumps(self._make_env()))
            f.create_file("meta.json", "[]")
            for member, source in sources.items():
                f.copy_file_contents(source, member)
        finally:
            f.close()


def _op_io(spec: NDJSON | JSON) -> OpIO:
    assert isinstance(spec, NDJSON)
    return OpIO(dtype=spec.dtype, shape=spec.shape)


class File:
    def __init__(self, path):
        # The PAX default writes plain ustar headers, and falls back to a PAX `path`
        # record only for a name too long for the ustar name and prefix fields.
        self.tar = tarfile.open(path, "w")

    def make_artifacts_folders(self):
        self.create_file("meta_artifacts/.keep", ".keep")
        self.create_file("ops_artifacts/.keep", ".keep")
        self.create_file("variant_artifacts/extra_modules/.keep", ".keep")
        self.create_file("variant_artifacts/extra_files/.keep", ".keep")

    def create_file(self, path, content: str):
        data = io.BytesIO(content.encode())
        info = tarfile.TarInfo(path)
        info.size = len(data.getvalue())
        self.tar.addfile(info, data)

    def copy_file_contents(self, src: str, dst: str) -> None:
        """Stores the file at `src` as a regular member, following a symbolic link,
        which an artifact must not contain."""
        info = tarfile.TarInfo(dst)
        info.size = os.path.getsize(src)
        with open(src, "rb") as source:
            self.tar.addfile(info, source)

    def copy(self, src, dst, should_exclude_pycache: bool = False):
        def prepare(tarinfo):
            if "__pycache__" in tarinfo.name and should_exclude_pycache:
                return None
            # A fractional mtime has no ustar field, and would force a PAX header
            # member; so would a uid or gid above the octal field's range. Zeroed
            # ownership also keeps the archive reproducible across build machines.
            tarinfo.mtime = int(tarinfo.mtime)
            tarinfo.uid = 0
            tarinfo.gid = 0
            tarinfo.uname = ""
            tarinfo.gname = ""
            return tarinfo

        self.tar.add(src, dst, filter=prepare)

    def close(self):
        self.tar.close()
