"""The ONNX builder: what it writes, that the artifact runs like the model it packs, and
what it refuses before writing anything.

Needs `onnx`. The CI leg of the compiler installs it and runs this file; the other legs
skip it, because installing `onnx` there would also enable the long compiler suite."""

import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
import pytest

from fnnx.envs._common import select_pip_deps
from fnnx.extras.builder import OnnxBuilder
from fnnx.extras.pydantic_models.manifest import JSON, NDJSON
from fnnx.runtime import Runtime
from fnnx.spec import schema
from fnnx.validators.jsonschema import validate_jsonschema
from fnnx.validators.model_schema import (
    validate_manifest,
    validate_op_instances,
    validate_variant,
)
from fnnx.variants.pipeline import validate_pipeline

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # type: ignore[import-not-found]  # noqa: E402

IR_VERSION = 8
OPSET = 13
WEIGHTS = np.arange(6, dtype=np.float32).reshape(3, 2) / 4


def _ndjson(name: str, dtype: str, shape: list[int | str]) -> NDJSON:
    return NDJSON(name=name, content_type="NDJSON", dtype=dtype, shape=shape)


def _model(
    nodes: list[Any],
    inputs: list[Any],
    outputs: list[Any],
    initializers: list[Any] | None = None,
    opsets: list[Any] | None = None,
) -> Any:
    graph = helper.make_graph(nodes, "graph", inputs, outputs, initializers or [])
    model = helper.make_model(
        graph, opset_imports=opsets or [helper.make_opsetid("", OPSET)]
    )
    model.ir_version = IR_VERSION
    return model


def _linear_model() -> Any:
    return _model(
        [helper.make_node("MatMul", ["x", "W"], ["y"])],
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 2])],
        [numpy_helper.from_array(WEIGHTS, "W")],
    )


def _multi_io_model() -> Any:
    """Two float inputs that a swap would change the result of, and an int path."""
    two = numpy_helper.from_array(np.array(2, dtype=np.int64), "two")
    return _model(
        [
            helper.make_node("Sub", ["a", "b"], ["difference"]),
            helper.make_node("Mul", ["c", "two"], ["doubled"]),
        ],
        [
            helper.make_tensor_value_info("a", TensorProto.FLOAT, ["N", 2]),
            helper.make_tensor_value_info("b", TensorProto.FLOAT, ["N", 2]),
            helper.make_tensor_value_info("c", TensorProto.INT64, ["N"]),
        ],
        [
            helper.make_tensor_value_info("difference", TensorProto.FLOAT, ["N", 2]),
            helper.make_tensor_value_info("doubled", TensorProto.INT64, ["N"]),
        ],
        [two],
    )


class OnnxBuilderTestCase(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def _save_model(self, model: Any, name: str = "model.onnx", **kwargs: Any) -> Path:
        path = self.root / name
        onnx.save_model(model, str(path), **kwargs)
        return path

    def _linear_builder(self, model_path: Path | None = None) -> OnnxBuilder:
        builder = OnnxBuilder(str(model_path or self._save_model(_linear_model())))
        builder.add_input(_ndjson("x", "Array[float32]", ["batch", 3]))
        builder.add_output(_ndjson("y", "Array[float32]", ["batch", 2]))
        return builder

    def _save(self, builder: OnnxBuilder) -> Path:
        archive = self.root / "artifact.fnnx"
        builder.save(str(archive))
        return archive

    def _read_json(self, archive: Path, member: str) -> Any:
        with tarfile.open(archive) as tar:
            handle = tar.extractfile(member)
            assert handle is not None
            return json.load(handle)


class TestArtifact(OnnxBuilderTestCase):
    def test_runtime_matches_onnxruntime_on_the_same_file(self) -> None:
        model_path = self._save_model(_linear_model())
        archive = self._save(self._linear_builder(model_path))
        session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        runtime = Runtime(str(archive))
        rng = np.random.default_rng(0)

        for batch_size in (1, 4):
            with self.subTest(batch_size=batch_size):
                x = rng.normal(size=(batch_size, 3)).astype(np.float32)
                result = runtime.compute({"x": x}, {})
                (expected,) = session.run(None, {"x": x})
                self.assertEqual(result["y"].dtype, np.float32)
                self.assertEqual(result["y"].shape, (batch_size, 2))
                np.testing.assert_array_equal(result["y"], expected)

    def test_several_inputs_and_outputs_bind_by_position(self) -> None:
        builder = OnnxBuilder(str(self._save_model(_multi_io_model())))
        builder.add_input(_ndjson("minuend", "Array[float32]", ["batch", 2]))
        builder.add_input(_ndjson("subtrahend", "Array[float32]", ["batch", 2]))
        builder.add_input(_ndjson("count", "Array[int64]", ["batch"]))
        builder.add_output(_ndjson("delta", "Array[float32]", ["batch", 2]))
        builder.add_output(_ndjson("twice", "Array[int64]", ["batch"]))
        runtime = Runtime(str(self._save(builder)))

        result = runtime.compute(
            {
                "minuend": np.array([[5.0, 7.0]], dtype=np.float32),
                "subtrahend": np.array([[1.0, 2.0]], dtype=np.float32),
                "count": np.array([3], dtype=np.int64),
            },
            {},
        )

        np.testing.assert_array_equal(result["delta"], [[4.0, 5.0]])
        np.testing.assert_array_equal(result["twice"], [6])
        self.assertEqual(result["twice"].dtype, np.int64)

    def test_files_follow_the_spec_schemas(self) -> None:
        builder = self._linear_builder()
        builder.set_producer_info("producer", "2.0", ["example.org::tag:v1"])
        builder.define_dtype("ext::unused", {"type": "object"})
        builder.add_runtime_dependency("numpy==2.0.0")
        archive = self._save(builder)

        with tarfile.open(archive) as tar:
            members = tar.getmembers()
        self.assertEqual(
            [member.name for member in members],
            [
                "manifest.json",
                "ops.json",
                "variant_config.json",
                "dtypes.json",
                "env.json",
                "meta.json",
                "ops_artifacts/model/model.onnx",
            ],
        )
        self.assertTrue(all(member.isfile() for member in members))

        manifest = self._read_json(archive, "manifest.json")
        ops = self._read_json(archive, "ops.json")
        variant_config = self._read_json(archive, "variant_config.json")
        env = self._read_json(archive, "env.json")
        validate_manifest(manifest)
        validate_op_instances(ops)
        validate_variant("pipeline", variant_config)
        validate_pipeline(manifest, ops, variant_config)
        env_schemas = cast(dict[str, dict[str, Any]], schema["envs"])
        validate_jsonschema(
            env["python3::conda_pip"], env_schemas["python3::conda_pip"]
        )

        self.assertEqual(manifest["variant"], "pipeline")
        self.assertEqual(manifest["producer_tags"], ["example.org::tag:v1"])
        self.assertEqual(
            ops,
            [
                {
                    "id": "model",
                    "op": "ONNX_v1",
                    "inputs": [{"dtype": "Array[float32]", "shape": ["batch", 3]}],
                    "outputs": [{"dtype": "Array[float32]", "shape": ["batch", 2]}],
                    "attributes": {
                        "opsets": [{"domain": "ai.onnx", "version": OPSET}],
                        "has_external_data": False,
                        "onnx_ir_version": IR_VERSION,
                    },
                    "dynamic_attributes": {},
                }
            ],
        )
        self.assertEqual(
            variant_config,
            {
                "nodes": [
                    {
                        "op_instance_id": "model",
                        "inputs": ["x"],
                        "outputs": ["y"],
                        "extra_dynattrs": {},
                    }
                ]
            },
        )
        self.assertEqual(
            self._read_json(archive, "dtypes.json"), {"ext::unused": {"type": "object"}}
        )
        self.assertEqual(self._read_json(archive, "meta.json"), [])

    def test_opsets_are_read_from_the_model(self) -> None:
        model = _model(
            [helper.make_node("Identity", ["x"], ["y"])],
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N"])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N"])],
            opsets=[helper.make_opsetid("", 15), helper.make_opsetid("ai.onnx.ml", 3)],
        )
        builder = OnnxBuilder(str(self._save_model(model)))
        builder.add_input(_ndjson("x", "Array[float32]", ["batch"]))
        builder.add_output(_ndjson("y", "Array[float32]", ["batch"]))

        attributes = self._read_json(self._save(builder), "ops.json")[0]["attributes"]

        self.assertEqual(
            attributes["opsets"],
            [
                {"domain": "ai.onnx", "version": 15},
                {"domain": "ai.onnx.ml", "version": 3},
            ],
        )

    def test_a_graph_input_with_an_initializer_is_not_bound(self) -> None:
        model = _model(
            [helper.make_node("Add", ["x", "offset"], ["y"])],
            [
                helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 2]),
                helper.make_tensor_value_info("offset", TensorProto.FLOAT, [2]),
            ],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 2])],
            [numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), "offset")],
        )
        builder = OnnxBuilder(str(self._save_model(model)))
        builder.add_input(_ndjson("x", "Array[float32]", ["batch", 2]))
        builder.add_output(_ndjson("y", "Array[float32]", ["batch", 2]))

        result = Runtime(str(self._save(builder))).compute(
            {"x": np.zeros((1, 2), dtype=np.float32)}, {}
        )

        np.testing.assert_array_equal(result["y"], [[1.0, 2.0]])
        with self.assertRaisesRegex(ValueError, "`offset`.*initializer"):
            builder.add_input(_ndjson("offset", "Array[float32]", [2]))


class TestDependencies(OnnxBuilderTestCase):
    def test_cpu_and_cuda_select_their_onnxruntime(self) -> None:
        builder = self._linear_builder()
        builder.add_build_dependency("pip==24.0")
        builder.add_runtime_dependency("onnxruntime==1.22.0", accelerator=["cpu"])
        builder.add_runtime_dependency(
            "onnxruntime-gpu==1.22.0",
            extra_pip_args="--no-deps",
            accelerator=["cuda"],
            os=["linux"],
            platform=["x86_64"],
        )
        builder.add_runtime_dependency("numpy==2.0.0")
        builder.add_fnnx_runtime_dependency()

        env = self._read_json(self._save(builder), "env.json")["python3::conda_pip"]
        env_schemas = cast(dict[str, dict[str, Any]], schema["envs"])
        validate_jsonschema(env, env_schemas["python3::conda_pip"])

        self.assertEqual(env["build_dependencies"], ["pip==24.0"])
        self.assertEqual(
            env["dependencies"][1]["condition"],
            {"platform": ["x86_64"], "os": ["linux"], "accelerator": ["cuda"]},
        )
        fnnx_package = env["dependencies"][3]["package"]
        self.assertRegex(fnnx_package, r"^fnnx==")
        with (
            patch("platform.system", return_value="Linux"),
            patch("platform.machine", return_value="x86_64"),
        ):
            cpu = select_pip_deps(env["dependencies"], "cpu")
            cuda = select_pip_deps(env["dependencies"], "cuda")
        self.assertEqual(
            [dep["package"] for dep in cpu],
            ["onnxruntime==1.22.0", "numpy==2.0.0", fnnx_package],
        )
        self.assertEqual(
            [dep["package"] for dep in cuda],
            ["onnxruntime-gpu==1.22.0", "numpy==2.0.0", fnnx_package],
        )
        self.assertEqual(cuda[0]["extra_pip_args"], "--no-deps")


class TestExternalData(OnnxBuilderTestCase):
    def _save_with_external_data(self, location: str) -> Path:
        (self.root / location).parent.mkdir(parents=True, exist_ok=True)
        return self._save_model(
            _linear_model(),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location=location,
            size_threshold=0,
        )

    def test_external_data_is_copied_next_to_the_model(self) -> None:
        model_path = self._save_with_external_data("weights/linear.bin")
        archive = self._save(self._linear_builder(model_path))

        with tarfile.open(archive) as tar:
            self.assertIn("ops_artifacts/model/weights/linear.bin", tar.getnames())
        attributes = self._read_json(archive, "ops.json")[0]["attributes"]
        self.assertTrue(attributes["has_external_data"])

        x = np.ones((2, 3), dtype=np.float32)
        result = Runtime(str(archive)).compute({"x": x}, {})
        np.testing.assert_allclose(result["y"], x @ WEIGHTS)

    def test_symbolic_links_are_stored_as_regular_files(self) -> None:
        model_path = self._save_with_external_data("linear.bin")
        linked = self.root / "linked"
        linked.mkdir()
        (linked / "model.onnx").symlink_to(model_path)
        (linked / "linear.bin").symlink_to(self.root / "linear.bin")

        archive = self._save(self._linear_builder(linked / "model.onnx"))

        with tarfile.open(archive) as tar:
            members = {member.name: member for member in tar.getmembers()}
        for name in (
            "ops_artifacts/model/model.onnx",
            "ops_artifacts/model/linear.bin",
        ):
            with self.subTest(member=name):
                self.assertTrue(members[name].isfile())
                self.assertGreater(members[name].size, 0)

    def _with_location(self, location: str) -> Path:
        model = _linear_model()
        weights = model.graph.initializer[0]
        weights.ClearField("raw_data")
        weights.ClearField("float_data")
        weights.data_location = TensorProto.EXTERNAL
        entry = weights.external_data.add()
        entry.key = "location"
        entry.value = location
        return self._save_model(model, name="refs/model.onnx")

    def test_references_outside_the_model_directory_are_refused(self) -> None:
        (self.root / "refs").mkdir()
        (self.root / "outside.bin").write_bytes(b"\0" * 24)
        cases = {
            str(self.root / "outside.bin"): (ValueError, "not a path inside"),
            "../outside.bin": (ValueError, "not a path inside"),
            "missing.bin": (FileNotFoundError, "does not exist"),
        }
        for location, (error, message) in cases.items():
            with self.subTest(location=location):
                with self.assertRaisesRegex(error, message):
                    OnnxBuilder(str(self._with_location(location)))


class TestRefusals(OnnxBuilderTestCase):
    def _multi_io_builder(self) -> OnnxBuilder:
        return OnnxBuilder(str(self._save_model(_multi_io_model())))

    def test_json_content_type_is_refused(self) -> None:
        builder = self._multi_io_builder()
        record = JSON(name="record", content_type="JSON", dtype="ext::record")
        builder.define_dtype("ext::record", {"type": "object"})
        for add in (builder.add_input, builder.add_output):
            with self.subTest(add=add.__name__):
                with self.assertRaisesRegex(ValueError, "JSON content type"):
                    add(record)

    def test_extra_inputs_and_outputs_are_refused(self) -> None:
        builder = self._linear_builder()
        with self.assertRaisesRegex(ValueError, "input number 2.*1 graph input"):
            builder.add_input(_ndjson("z", "Array[float32]", ["batch", 3]))
        with self.assertRaisesRegex(ValueError, "output number 2.*1 graph output"):
            builder.add_output(_ndjson("z", "Array[float32]", ["batch", 2]))

    def test_missing_inputs_and_outputs_are_refused_on_save(self) -> None:
        builder = self._multi_io_builder()
        builder.add_input(_ndjson("a", "Array[float32]", ["batch", 2]))
        with self.assertRaisesRegex(ValueError, r"3 graph input.*\['b', 'c'\]"):
            builder.save(str(self.root / "artifact.fnnx"))

        builder.add_input(_ndjson("b", "Array[float32]", ["batch", 2]))
        builder.add_input(_ndjson("c", "Array[int64]", ["batch"]))
        with self.assertRaisesRegex(ValueError, "2 graph output"):
            builder.save(str(self.root / "artifact.fnnx"))
        self.assertFalse((self.root / "artifact.fnnx").exists())

    def test_graph_names_in_another_order_are_refused(self) -> None:
        builder = self._multi_io_builder()
        with self.assertRaisesRegex(ValueError, "`b` is declared at position 0"):
            builder.add_input(_ndjson("b", "Array[float32]", ["batch", 2]))
        with self.assertRaisesRegex(ValueError, "`doubled` is declared at position 0"):
            builder.add_output(_ndjson("doubled", "Array[float32]", ["batch", 2]))

    def test_mismatching_declarations_are_refused(self) -> None:
        cases = {
            "dtype": (
                _ndjson("x", "Array[float64]", ["batch", 3]),
                "declared as Array\\[float64\\].*tensor\\(FLOAT\\)",
            ),
            "rank": (_ndjson("x", "Array[float32]", ["batch"]), "rank 1.*rank 2"),
            "fixed dimension": (
                _ndjson("x", "Array[float32]", ["batch", 4]),
                "axis 1 as 4, but the graph has 3",
            ),
            "symbolic dimension": (
                _ndjson("x", "Array[float32]", [8, 3]),
                "axis 0 as 8, but the graph has the symbolic `N`",
            ),
            "container": (
                _ndjson("x", "NDContainer[float]", ["batch", 3]),
                "declared as NDContainer",
            ),
        }
        model_path = self._save_model(_linear_model())
        for case, (spec, message) in cases.items():
            with self.subTest(case=case):
                with self.assertRaisesRegex(ValueError, message):
                    OnnxBuilder(str(model_path)).add_input(spec)

    def test_types_without_an_fnnx_dtype_are_refused(self) -> None:
        model = _model(
            [
                helper.make_node("Cast", ["x"], ["wide"], to=TensorProto.FLOAT),
                helper.make_node("SequenceConstruct", ["wide"], ["items"]),
            ],
            [helper.make_tensor_value_info("x", TensorProto.FLOAT16, ["N"])],
            [helper.make_tensor_sequence_value_info("items", TensorProto.FLOAT, None)],
        )
        builder = OnnxBuilder(str(self._save_model(model)))
        with self.assertRaisesRegex(ValueError, "tensor\\(FLOAT16\\).*no FNNX dtype"):
            builder.add_input(_ndjson("x", "Array[float32]", ["batch"]))
        with self.assertRaisesRegex(ValueError, "sequence_type.*no FNNX dtype"):
            builder.add_output(_ndjson("items", "Array[float32]", ["batch"]))

    def test_duplicate_names_are_refused(self) -> None:
        builder = self._multi_io_builder()
        builder.add_input(_ndjson("a", "Array[float32]", ["batch", 2]))
        with self.assertRaisesRegex(ValueError, "`a` is already declared"):
            builder.add_input(_ndjson("a", "Array[float32]", ["batch", 2]))
        with self.assertRaisesRegex(ValueError, "`a` is already declared"):
            builder.add_output(_ndjson("a", "Array[float32]", ["batch", 2]))
        builder.add_output(_ndjson("delta", "Array[float32]", ["batch", 2]))
        with self.assertRaisesRegex(ValueError, "`delta` is already declared"):
            builder.add_output(_ndjson("delta", "Array[int64]", ["batch"]))
        with self.assertRaisesRegex(ValueError, "`delta` is already declared"):
            builder.add_input(_ndjson("delta", "Array[float32]", ["batch", 2]))

    def test_a_file_without_a_graph_is_refused(self) -> None:
        empty = self.root / "empty.onnx"
        empty.touch()

        with self.assertRaisesRegex(ValueError, "no ONNX graph with an output"):
            OnnxBuilder(str(empty))

    def test_saving_over_the_model_files_is_refused(self) -> None:
        model_path = self._save_model(
            _linear_model(),
            save_as_external_data=True,
            location="weights.bin",
            size_threshold=0,
        )
        builder = self._linear_builder(model_path)

        for source in (model_path, self.root / "weights.bin"):
            with self.subTest(source=source.name):
                content = source.read_bytes()
                with self.assertRaisesRegex(ValueError, "would overwrite"):
                    builder.save(str(source))
                self.assertEqual(source.read_bytes(), content)

    def test_external_data_named_like_the_packed_model_is_refused(self) -> None:
        model_path = self._save_model(
            _linear_model(),
            "net.onnx",
            save_as_external_data=True,
            location="model.onnx",
            size_threshold=0,
        )

        with self.assertRaisesRegex(ValueError, "under another name"):
            self._save(self._linear_builder(model_path))

    def test_unsupported_opset_domains_are_refused(self) -> None:
        model = _model(
            [helper.make_node("Identity", ["x"], ["y"])],
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N"])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N"])],
            opsets=[
                helper.make_opsetid("", OPSET),
                helper.make_opsetid("com.microsoft", 1),
            ],
        )
        with self.assertRaisesRegex(ValueError, "`com.microsoft`"):
            OnnxBuilder(str(self._save_model(model)))


if __name__ == "__main__":
    unittest.main()
