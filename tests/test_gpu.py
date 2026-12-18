"""Opt-in synthetic engine tests. These do not measure SDXL image quality.

TENSORRT_TEST_GPU=1 python custom_nodes/TensorRTNodes/tests/test_gpu.py
Set TENSORRT_TEST_PRECISIONS to a comma-separated subset when investigating a backend.
"""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import weakref
from unittest.mock import patch

import test_regressions as support
import torch

from trtnodes.runtime import TensorRTUNet, validate_interface


class SmallUNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2048, 2048)

    def forward(self, x, timestep, context, y, transformer_options):
        return (x + self.linear(context).mean((1, 2)).reshape(-1, 1, 1, 1)
                + y.mean(1).reshape(-1, 1, 1, 1) + timestep.to(x.dtype).reshape(-1, 1, 1, 1) * 0.001)


@unittest.skipUnless(os.environ.get("TENSORRT_TEST_GPU") == "1", "Set TENSORRT_TEST_GPU=1 to build CUDA engines")
class EngineTests(unittest.TestCase):
    def test_build_releases_builder_without_creating_runtime(self):
        torch.set_grad_enabled(False)
        trt = support.exporter.validate_precision("fp16")
        builder, parser = trt.Builder, trt.OnnxParser
        references = []

        def track(factory, *args):
            resource = factory(*args)
            references.append(weakref.ref(resource))
            return resource

        support.TEST_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=support.TEST_ROOT) as temporary:
            root = Path(temporary)
            model = SmallUNet().cuda().half()
            onnx = support.exporter._export_onnx(model, root / "model.onnx", 64, 64, 77, "fp16")
            with patch.object(trt, "Builder", new=lambda logger: track(builder, logger)), \
                 patch.object(trt, "OnnxParser", new=lambda network, logger: track(parser, network, logger)), \
                 patch.object(trt, "Runtime", side_effect=AssertionError("Export must not deserialize the engine")):
                support.exporter._build_engine(onnx, root / "candidate.engine", 64,
                    {"min": 77, "opt": 77, "max": 154}, (1, 4, 8, 8), 0, "fp16")
            self.assertEqual(len(references), 2)
            self.assertTrue(all(reference() is None for reference in references))

    def test_failed_parser_cleans_staging(self):
        support.TEST_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=support.TEST_ROOT) as temporary:
            root = Path(temporary)
            onnx = root / "invalid.onnx"
            onnx.write_bytes(b"invalid ONNX")
            with self.assertRaisesRegex(support.manifest.ManifestError, "parser failed"):
                support.exporter._build_engine(onnx, root / "candidate.engine", 64,
                    {"min": 77, "opt": 77, "max": 154}, (1, 4, 8, 8), 0, "fp16")
            self.assertFalse((root / "candidate.engine").exists())
        self.assertFalse(root.exists())

    def test_precisions_replacement_batching_and_release(self):
        torch.set_grad_enabled(False)
        torch.set_num_threads(4)
        torch.manual_seed(812)
        support.TEST_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=support.TEST_ROOT) as temporary:
            root = Path(temporary)
            state = SmallUNet().state_dict()
            x = torch.randn(2, 4, 8, 8, device="cuda")
            timestep = torch.tensor([500., 700.], device="cuda")
            context = torch.randn(2, 100, 2048, device="cuda")
            adm = torch.randn(2, 2816, device="cuda")
            runtime = None
            try:
                for index, precision in enumerate(os.environ.get("TENSORRT_TEST_PRECISIONS", ",".join(support.manifest.PRECISIONS)).split(",")):
                    with self.subTest(precision=precision):
                        model = SmallUNet().to(device="cuda", dtype=support.exporter.DTYPES[precision])
                        model.load_state_dict(copy.deepcopy(state))
                        candidate = root / "candidate.engine"
                        onnx = support.exporter._export_onnx(model, root / f"{precision}.onnx", 64, 64, 77, precision)
                        maximum = 154 + index
                        profile = {"min": 77, "opt": 77 + index, "max": maximum}
                        requirements = support.exporter._build_engine(onnx, candidate, 64,
                            profile, (1, 4, 8, 8), 0, precision)
                        support.manifest.publish_engine(root / "package", support.SOURCE, candidate, (64, 64),
                                                        precision, requirements, root)
                        (root / "previous.engine").unlink(missing_ok=True)
                        (root / "previous.json").unlink(missing_ok=True)
                        if runtime is None:
                            runtime = TensorRTUNet(support.manifest.load_manifest(root / "package"))
                        result = runtime(x, timestep, context=context, y=adm)
                        self.assertEqual(runtime._loaded.profile, (77, 77 + index, maximum))
                        dtype = support.exporter.DTYPES[precision]
                        expected = model(x.to(dtype), timestep, context.to(dtype), adm.to(dtype), {}).float()
                        self.assertEqual(result.shape, x.shape)
                        self.assertEqual(result.dtype, x.dtype)
                        torch.testing.assert_close(result, expected, rtol=0.04, atol=0.03)
                        for tokens in (77, maximum):
                            runtime(x[:1], timestep[:1], context=context[:1, :1].expand(1, tokens, 2048), y=adm[:1])
                        for tokens in (76, maximum + 1):
                            with self.assertRaisesRegex(RuntimeError, f"supports 77-{maximum}"):
                                runtime(x[:1], timestep[:1], context=context[:1, :1].expand(1, tokens, 2048), y=adm[:1])
                        for _ in range(3):
                            runtime.release()
                            self.assertEqual(runtime.resident_memory(), 0)
                            self.assertIsNone(runtime._runtime)
                            runtime(x[:1], timestep[:1], context=context[:1], y=adm[:1])
                model = SmallUNet().cuda().half()
                model.load_state_dict(state)
                onnx = support.exporter._export_onnx(model, root / "second.onnx", 128, 64, 77, "fp16")
                requirements = support.exporter._build_engine(onnx, candidate, 64,
                    {"min": 77, "opt": 77, "max": 154}, (1, 4, 8, 16), 0, "fp16")
                support.manifest.publish_engine(root / "package", support.SOURCE, candidate, (128, 64),
                                                "fp16", requirements, root)
                self.assertEqual(len(support.manifest.load_manifest(root / "package").engines), 2)
                wide = torch.randn(1, 4, 8, 16, device="cuda")
                self.assertEqual(runtime(wide, timestep[:1], context=context[:1], y=adm[:1]).shape, wide.shape)
                self.assertEqual(runtime(x[:1], timestep[:1], context=context[:1], y=adm[:1]).shape, x[:1].shape)
                runtime.release()
                data = support.manifest.read_manifest(root / "package")
                next(item for item in data["engines"] if item["image_size"] == [128, 64])["requirements"]["gpu_name"] = "Other GPU"
                (root / "package" / "manifest.json").write_text(json.dumps(data))
                runtime = TensorRTUNet(support.manifest.load_manifest(root / "package"))
                runtime(x[:1], timestep[:1], context=context[:1], y=adm[:1])
                with self.assertRaisesRegex(support.manifest.ManifestError, "Other GPU"):
                    runtime(wide, timestep[:1], context=context[:1], y=adm[:1])
            finally:
                if runtime is not None:
                    runtime.release()

    def test_configurable_batch_size_build_and_execution(self):
        torch.set_grad_enabled(False)
        torch.set_num_threads(4)
        torch.manual_seed(913)
        trt = support.exporter.validate_precision("fp16")
        support.TEST_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=support.TEST_ROOT) as temporary:
            root = Path(temporary)
            model = SmallUNet().cuda().half()
            candidate = root / "candidate.engine"
            onnx = support.exporter._export_onnx(model, root / "batch2.onnx", 64, 64, 77, "fp16", batch_size=2)
            requirements = support.exporter._build_engine(onnx, candidate, 64,
                {"min": 77, "opt": 77, "max": 154}, (2, 4, 8, 8), 0, "fp16")

            logger = trt.Logger(trt.Logger.ERROR)
            runtime_trt = trt.Runtime(logger)
            built = runtime_trt.deserialize_cuda_engine(candidate.read_bytes())
            try:
                with self.assertRaisesRegex(support.manifest.ManifestError, "Invalid TensorRT interface for latent"):
                    validate_interface(built, trt, (4, 8, 8), batch_size=1)
            finally:
                built = None
                runtime_trt = None

            support.manifest.publish_engine(root / "package", support.SOURCE, candidate, (64, 64),
                                            "fp16", requirements, root)
            runtime = TensorRTUNet(support.manifest.load_manifest(root / "package"))
            try:
                for batch in (1, 2, 3, 4):
                    with self.subTest(batch=batch):
                        x = torch.randn(batch, 4, 8, 8, device="cuda")
                        timestep = torch.linspace(200.0, 800.0, batch, device="cuda")
                        context = torch.randn(batch, 100, 2048, device="cuda")
                        adm = torch.randn(batch, 2816, device="cuda")
                        result = runtime(x, timestep, context=context, y=adm)
                        self.assertEqual(runtime._loaded.batch_size, 2)
                        expected = model(x.half(), timestep, context.half(), adm.half(), {}).float()
                        self.assertEqual(result.shape, x.shape)
                        self.assertEqual(result.dtype, x.dtype)
                        torch.testing.assert_close(result, expected, rtol=0.04, atol=0.03)
            finally:
                runtime.release()

    def test_build_cancellation_raises_interrupt_and_writes_no_engine(self):
        torch.set_grad_enabled(False)
        support.TEST_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=support.TEST_ROOT) as temporary:
            root = Path(temporary)
            model = SmallUNet().cuda().half()
            onnx = support.exporter._export_onnx(model, root / "cancel.onnx", 64, 64, 77, "fp16")
            candidate = root / "candidate.engine"
            with patch.object(support.exporter.comfy.model_management, "processing_interrupted", return_value=True), \
                 self.assertRaises(support.exporter.comfy.model_management.InterruptProcessingException):
                support.exporter._build_engine(onnx, candidate, 64, {"min": 77, "opt": 77, "max": 154}, (1, 4, 8, 8), 0, "fp16")
            self.assertFalse(candidate.exists())

    def test_timing_cache_created_reused_and_recovers_from_corrupt_file(self):
        torch.set_grad_enabled(False)
        support.TEST_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=support.TEST_ROOT) as temporary:
            root = Path(temporary)
            cache_dir = root / ".timing_cache"
            model = SmallUNet().cuda().half()
            onnx = support.exporter._export_onnx(model, root / "cache.onnx", 64, 64, 77, "fp16")
            support.exporter._build_engine(onnx, root / "first.engine", 64, {"min": 77, "opt": 77, "max": 154}, (1, 4, 8, 8), 0, "fp16", cache_dir)
            caches = list(cache_dir.glob("*.cache"))
            self.assertEqual(len(caches), 1)
            self.assertGreater(caches[0].stat().st_size, 0)
            support.exporter._build_engine(onnx, root / "second.engine", 64, {"min": 77, "opt": 77, "max": 154}, (1, 4, 8, 8), 0, "fp16", cache_dir)
            self.assertTrue((root / "second.engine").is_file())
            caches[0].write_bytes(b"not a valid tensorrt timing cache")
            support.exporter._build_engine(onnx, root / "third.engine", 64, {"min": 77, "opt": 77, "max": 154}, (1, 4, 8, 8), 0, "fp16", cache_dir)
            self.assertTrue((root / "third.engine").is_file())
            self.assertGreater(caches[0].stat().st_size, len(b"not a valid tensorrt timing cache"))


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
