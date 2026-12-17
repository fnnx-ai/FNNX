from __future__ import annotations

import math
import warnings
from os.path import basename, normpath
from os.path import join as pjoin
from typing import Any

from fnnx.dtypes import NDContainer
from fnnx.onnx_map import map_schema, parse_map_dtype
from fnnx.ops._base import BaseOp, OpOutput
from fnnx.validators.jsonschema import validate_jsonschema

try:
    import onnxruntime as ort  # type: ignore
except ImportError:
    ort = None

from fnnx.utils import to_thread

CPU_EXECUTION_PROVIDER = "CPUExecutionProvider"
CUDA_EXECUTION_PROVIDER = "CUDAExecutionProvider"
SUPPORTED_OPSET_DOMAINS = frozenset({"ai.onnx", "ai.onnx.ml"})


def _map_input(
    data: object, dtype: str, key: str, value: str
) -> dict[str | int, str | int | float]:
    if (
        not isinstance(data, NDContainer)
        or data.dtype != dtype[12:-1]
        or data.shape != (1,)
        or len(data.data) != 1
    ):
        raise ValueError(f"Expected a single {dtype} object")
    item = data.data[0]
    validate_jsonschema(item, map_schema(key, value))
    keys, values = item["keys"], item["values"]
    if len(keys) != len(values):
        raise ValueError("ONNX map keys and values must have equal lengths")
    if value in ("float32", "float64"):
        values = [float(number) for number in values]
        if not all(math.isfinite(number) for number in values):
            raise ValueError("ONNX map numbers must be finite")
    return dict(zip(keys, values, strict=True))


class OnnxOp_V1(BaseOp):
    def warmup(
        self,
    ) -> OnnxOp_V1:
        self.model_path = pjoin(self.artifact_path, "model.onnx")
        op_instance_id = basename(normpath(self.artifact_path))
        for opset in self.attributes.get("opsets", []):
            domain = opset.get("domain")
            if domain not in SUPPORTED_OPSET_DOMAINS:
                raise RuntimeError(
                    f"ONNX op instance `{op_instance_id}` declares unsupported "
                    f"opset domain `{domain}`"
                )
        if not ort:
            raise ImportError("onnxruntime is not installed")
        if self._device_config.accelerator == "cuda":
            execution_providers = [CUDA_EXECUTION_PROVIDER, CPU_EXECUTION_PROVIDER]
        else:
            execution_providers = [CPU_EXECUTION_PROVIDER]
        session_options = ort.SessionOptions()
        try:
            self._sess = ort.InferenceSession(
                self.model_path,
                providers=execution_providers,
                sess_options=session_options,
            )
        except Exception as error:
            raise RuntimeError(
                f"Could not create ONNX Runtime session for op instance "
                f"`{op_instance_id}`: {error}"
            ) from error
        if (
            self._device_config.accelerator == "cuda"
            and CUDA_EXECUTION_PROVIDER not in self._sess.get_providers()
        ):
            warnings.warn(
                f"ONNX op instance `{op_instance_id}` requested CUDA, but ONNX Runtime "
                "runs it on the CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
        inputs, outputs = self._sess.get_inputs(), self._sess.get_outputs()
        self._ort_inputs = [i.name for i in inputs]
        self._ort_outputs = [o.name for o in outputs]
        self._verify_arity(op_instance_id)
        self._maps: dict[str, tuple[str, str, str]] = {}
        for spec, arg in zip(self.input_specs, inputs):
            dtype = spec["dtype"]
            mapping = parse_map_dtype(dtype)
            actual = getattr(arg, "type", "")
            if mapping is not None:
                key, value = mapping
                scalar = {"float32": "float", "float64": "double"}.get(value, value)
                if spec["shape"] != [1] or actual != f"map({key},tensor({scalar}))":
                    raise RuntimeError(f"Invalid ONNX map declaration for `{arg.name}`")
                self._maps[arg.name] = (dtype, key, value)
            elif actual.startswith("map("):
                raise RuntimeError(f"Missing ONNX map declaration for `{arg.name}`")
        if any(getattr(arg, "type", "").startswith("map(") for arg in outputs):
            raise RuntimeError("ONNX map outputs are unsupported")
        self._warmed_up = True
        return self

    def _verify_arity(self, op_instance_id: str) -> None:
        for role, declared, graph in (
            ("input", self.input_specs, self._ort_inputs),
            ("output", self.output_specs, self._ort_outputs),
        ):
            if len(declared) != len(graph):
                raise RuntimeError(
                    f"ONNX op instance `{op_instance_id}` declares {len(declared)} "
                    f"{role}(s), but its model has {len(graph)}"
                )

    def compute(
        self,
        inputs: list[Any],
        dynamic_attributes: dict[str, str],
        **kwargs: Any,
    ) -> OpOutput:
        if not self._warmed_up:
            raise RuntimeError("Op is not warmed up")
        feeds = dict(zip(self._ort_inputs, inputs))
        for name, mapping in self._maps.items():
            feeds[name] = _map_input(feeds[name], *mapping)
        outputs = self._sess.run(self._ort_outputs, feeds)
        return OpOutput(value=list(outputs), metadata={})

    async def compute_async(
        self,
        inputs: list[Any],
        dynamic_attributes: dict[str, str],
        **kwargs: Any,
    ) -> OpOutput:
        return await to_thread(self.executor, self.compute, inputs, dynamic_attributes)
