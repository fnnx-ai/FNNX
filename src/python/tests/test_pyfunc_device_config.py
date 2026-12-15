import tempfile
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from fnnx.device import DeviceConfig, DeviceMap
from fnnx.extras.builder import PyfuncBuilder, PyFuncSpec
from fnnx.extras.pydantic_models.manifest import JSON
from fnnx.handlers.local import LocalHandler
from fnnx.runtime import Runtime
from fnnx.variants.pyfunc import Context

_NEW_FIELD_MODEL = """
from fnnx.variants.pyfunc import PyFunc


class Model(PyFunc):
    def warmup(self):
        self.warmup_accelerator = self.fnnx_context.device_config.accelerator

    def compute(self, inputs, dynamic_attributes):
        device = self.fnnx_context.device_config
        return {
            "y": {
                "type": type(device).__name__,
                "accelerator": device.accelerator,
                "device_config": device.device_config,
                "warmup_accelerator": self.warmup_accelerator,
            }
        }

    async def compute_async(self, inputs, dynamic_attributes):
        return self.compute(inputs, dynamic_attributes)
"""

_OLD_NAMES_MODEL = """
from fnnx.variants.pyfunc import PyFunc


class Model(PyFunc):
    def warmup(self):
        pass

    def compute(self, inputs, dynamic_attributes):
        return {
            "y": {
                "accelerator": self.fnnx_context.accelerator.accelerator,
                "device": self.fnnx_context.device.accelerator,
            }
        }

    async def compute_async(self, inputs, dynamic_attributes):
        return self.compute(inputs, dynamic_attributes)
"""


def _deprecations(caught: list[warnings.WarningMessage]) -> list[str]:
    return [
        str(warning.message)
        for warning in caught
        if issubclass(warning.category, DeprecationWarning)
    ]


class _PyFuncModelTestCase(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _build(self, source: str) -> str:
        source_path = self.root / "model.py"
        source_path.write_text(source, encoding="utf-8")
        builder = PyfuncBuilder(PyFuncSpec(str(source_path), "Model"))
        builder.define_dtype("ext::record", {"type": "object"})
        builder.add_input(JSON(name="x", content_type="JSON", dtype="ext::record"))
        builder.add_output(JSON(name="y", content_type="JSON", dtype="ext::record"))
        artifact = self.root / "model.fnnx"
        builder.save(str(artifact))
        return str(artifact)

    def _runtime(self, source: str, device_map: str | DeviceMap | None) -> Runtime:
        runtime = Runtime(self._build(source), device_map=device_map)
        handler = runtime.handler
        assert isinstance(handler, LocalHandler)
        self.addCleanup(handler.executor.shutdown)
        self.addCleanup(handler.op_executor.shutdown)
        return runtime

    def _context(self, runtime: Runtime) -> Context:
        handler = runtime.handler
        assert isinstance(handler, LocalHandler)
        return getattr(handler.vrt, "context")


class TestPyFuncDeviceConfig(_PyFuncModelTestCase):
    def _device_seen_by_model(
        self, device_map: str | DeviceMap | None
    ) -> dict[str, Any]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            runtime = self._runtime(_NEW_FIELD_MODEL, device_map)
            result = runtime.compute({"x": {}}, {})["y"]
        self.assertEqual(_deprecations(caught), [])
        return result

    def test_accelerator_string(self) -> None:
        self.assertEqual(
            self._device_seen_by_model("cuda"),
            {
                "type": "DeviceConfig",
                "accelerator": "cuda",
                "device_config": None,
                "warmup_accelerator": "cuda",
            },
        )

    def test_device_map_with_dict_variant_device_config(self) -> None:
        device_map = DeviceMap(
            accelerator="cuda",
            node_device_map={},
            variant_device_config={"device_id": 1},
        )
        result = self._device_seen_by_model(device_map)
        self.assertEqual(result["accelerator"], "cuda")
        self.assertEqual(result["device_config"], {"device_id": 1})

    def test_device_map_with_string_variant_device_config(self) -> None:
        device_map = DeviceMap(
            accelerator="cuda", node_device_map={}, variant_device_config="cuda:1"
        )
        result = self._device_seen_by_model(device_map)
        self.assertEqual(result["accelerator"], "cuda")
        self.assertEqual(result["device_config"], "cuda:1")

    def test_default_device_map(self) -> None:
        result = self._device_seen_by_model(None)
        self.assertEqual(result["accelerator"], "cpu")
        self.assertIsNone(result["device_config"])


class TestDeprecatedDeviceNames(_PyFuncModelTestCase):
    def test_accelerator_returns_the_device_map_and_warns_at_the_caller(self) -> None:
        device_map = DeviceMap(accelerator="cuda", node_device_map={})
        context = self._context(self._runtime(_NEW_FIELD_MODEL, device_map))

        with self.assertWarnsRegex(
            DeprecationWarning, "device_config.accelerator"
        ) as caught:
            value = context.accelerator

        self.assertIs(value, device_map)
        self.assertEqual(caught.filename, __file__)

    def test_device_returns_the_device_map_without_a_warning(self) -> None:
        device_map = DeviceMap(accelerator="cuda", node_device_map={})
        context = self._context(self._runtime(_NEW_FIELD_MODEL, device_map))

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertIs(context.device, device_map)

    def test_warning_points_at_the_model_code(self) -> None:
        runtime = self._runtime(_OLD_NAMES_MODEL, "cuda")

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = runtime.compute({"x": {}}, {})["y"]

        self.assertEqual(result, {"accelerator": "cuda", "device": "cuda"})
        deprecations = [
            warning
            for warning in caught
            if issubclass(warning.category, DeprecationWarning)
        ]
        self.assertEqual(len(deprecations), 1)
        self.assertTrue(deprecations[0].filename.endswith("__pyfunc__.py"))


class TestContextConstructor(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(executor.shutdown)
        self.executor = executor

    def test_positional_plain_string(self) -> None:
        context = Context(self.directory, {}, self.executor, "cpu")

        self.assertEqual(context.device_config, DeviceConfig("cpu", None))
        with self.assertWarns(DeprecationWarning):
            self.assertEqual(context.accelerator, "cpu")
        self.assertEqual(context.device, "cpu")

    def test_plain_string_with_explicit_device_config(self) -> None:
        context = Context(
            self.directory, {}, self.executor, "cuda", device_config={"device_id": 1}
        )

        self.assertEqual(context.device_config, DeviceConfig("cuda", {"device_id": 1}))


if __name__ == "__main__":
    unittest.main()
