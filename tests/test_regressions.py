"""Run with ComfyUI's Python: python custom_nodes/TensorRTNodes/tests/test_regressions.py."""
import contextlib
import copy
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
import weakref
from unittest.mock import patch, Mock

ROOT = Path(__file__).resolve().parents[3]
TEST_ROOT = ROOT / "dev_temp" / "tensorrt"
sys.path.insert(0, str(ROOT))
sys.argv = [sys.argv[0], "--cpu"]
import comfy.options
comfy.options.enable_args_parsing()
package = types.ModuleType("trtnodes")
package.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules["trtnodes"] = package
manifest = importlib.import_module("trtnodes.manifest")
provenance = importlib.import_module("trtnodes.provenance")
loader = importlib.import_module("trtnodes.loader")
exporter = importlib.import_module("trtnodes.exporter")
import nodes
import torch
from comfy_execution.graph import DynamicPrompt, TopologicalSort
from comfy_execution.validation import validate_node_input

CHAIN = {"base_model": "base.safetensors", "loras": []}
SOURCE = {**CHAIN, "load_dtypes": {"model": "float32", "clip": "float32", "vae": "float32"}}
REQ = {"tensorrt_version": "11.4.0.106", "gpu_name": "Test GPU", "compute_capability": [12, 0]}


def lora(name="a.safetensors", model=0.8, clip=0.6):
    return {"name": name, "strength_model": model, "strength_clip": clip}


def graph(items):
    prompt = {"base": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CHAIN["base_model"]}}}
    model, clip = ["base", 0], ["base", 1]
    for i, item in enumerate(items):
        key = str(i)
        prompt[key] = {"class_type": "LoraLoader", "inputs": {"model": model, "clip": clip,
            "lora_name": item["name"], "strength_model": item["strength_model"], "strength_clip": item["strength_clip"]}}
        model, clip = [key, 0], [key, 1]
    prompt["export"] = {"class_type": "ExportTensorRTPackage", "inputs": {"model": model, "clip": clip, "vae": ["base", 2]}}
    return prompt


class SourceTests(unittest.TestCase):
    def recover(self, items):
        with patch.object(provenance, "resolve_source", return_value="source"):
            return provenance.recover_chain(DynamicPrompt(graph(items)), "export")

    def test_standard_chains(self):
        for items in ([], [lora()], [lora(), lora("b.safetensors", -0.5, 1.4)], [lora(), lora(), lora(model=0, clip=0)]):
            with self.subTest(items=items):
                self.assertEqual(self.recover(items), {**CHAIN, "loras": items})

    def test_chain_identity(self):
        a, b = lora(), lora("b.safetensors", -1, 0)
        chains = [CHAIN, {**CHAIN, "base_model": "nested/base.safetensors"},
                  {**CHAIN, "loras": [a]}, {**CHAIN, "loras": [b]},
                  {**CHAIN, "loras": [a, b]}, {**CHAIN, "loras": [b, a]},
                  {**CHAIN, "loras": [lora(model=0.9)]}, {**CHAIN, "loras": [lora(clip=0.9)]}]
        self.assertEqual(len({json.dumps(c, sort_keys=True) for c in chains}), len(chains))
        self.assertEqual(manifest.package_name(CHAIN), "base")
        self.assertEqual(manifest.package_name(CHAIN), manifest.package_name(copy.deepcopy(CHAIN)))
        self.assertEqual(manifest.package_name({**CHAIN, "loras": [lora(model=1)]}), manifest.package_name({**CHAIN, "loras": [lora(model=1.0)]}))

    def test_unknown_graph(self):
        prompt = graph([])
        prompt["base"]["class_type"] = "ModelMergeSimple"
        with self.assertRaisesRegex(manifest.ManifestError, "Cannot reconstruct MODEL"):
            provenance.recover_chain(DynamicPrompt(prompt), "export")

    def test_model_branch_without_clip_lora(self):
        prompt = graph([lora()])
        prompt["export"]["inputs"]["clip"] = ["base", 1]
        with patch.object(provenance, "resolve_source"):
            self.assertEqual(provenance.recover_chain(DynamicPrompt(prompt), "export")["loras"], [lora(clip=0)])

    def test_independent_intermediate_clip(self):
        prompt = graph([lora(), lora("b.safetensors")])
        prompt["1"]["inputs"]["clip"] = ["base", 1]
        with patch.object(provenance, "resolve_source"):
            self.assertEqual(provenance.recover_chain(DynamicPrompt(prompt), "export")["loras"], [lora(clip=0), lora("b.safetensors")])

    def test_clip_only_branch(self):
        prompt = graph([lora(model=2, clip=-0.4)])
        prompt["export"]["inputs"]["model"] = ["base", 0]
        with patch.object(provenance, "resolve_source"):
            self.assertEqual(provenance.recover_chain(DynamicPrompt(prompt), "export")["loras"], [lora(model=0, clip=-0.4)])

    def test_model_only_lora(self):
        prompt = graph([])
        prompt["lora"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["base", 0], "lora_name": "a.safetensors", "strength_model": -1.0}}
        prompt["export"]["inputs"]["model"] = ["lora", 0]
        with patch.object(provenance, "resolve_source"):
            self.assertEqual(provenance.recover_chain(DynamicPrompt(prompt), "export")["loras"], [lora(model=-1, clip=0)])

    def test_linked_setting(self):
        prompt = graph([lora()])
        prompt["0"]["inputs"]["strength_model"] = ["value", 0]
        with self.assertRaisesRegex(manifest.ManifestError, "linked or missing"):
            provenance.recover_chain(DynamicPrompt(prompt), "export")

    def test_missing_sources(self):
        for kind in ("checkpoints", "loras"):
            with patch.object(provenance.folder_paths, "get_full_path", return_value=None):
                with self.assertRaisesRegex(manifest.ManifestError, "missing.safetensors"):
                    provenance.resolve_source(kind, "missing.safetensors")

    def test_unsafe_paths(self):
        for name in ("../bad", "/bad", "dir/../../bad", "C:\\bad", "dir\\bad", "a//bad", "bad\0name"):
            with self.subTest(name=name), self.assertRaises(manifest.ManifestError):
                manifest.source_name(name)

    def test_additional_model_directories(self):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            root = Path(temporary)
            primary, extra = root / "primary", root / "extra"
            primary.mkdir()
            (extra / "nested").mkdir(parents=True)
            source = extra / "nested" / "exact.safetensors"
            source.write_bytes(b"source")
            for kind in ("checkpoints", "loras"):
                with patch.dict(provenance.folder_paths.folder_names_and_paths,
                                {kind: ([str(primary), str(extra)], {".safetensors"})}):
                    self.assertEqual(Path(provenance.resolve_source(kind, "nested/exact.safetensors")), source)
                    with self.assertRaisesRegex(manifest.ManifestError, "Missing"):
                        provenance.resolve_source(kind, "exact.safetensors")

    def test_reconstruct_order_and_strengths(self):
        items = [lora(model=-1, clip=0.3), lora(model=0, clip=0), lora(model=2, clip=-0.7)]
        with patch.object(provenance, "resolve_source", side_effect=lambda kind, name: name), \
             patch.object(provenance.comfy.sd, "load_checkpoint_guess_config", return_value=("model", "clip", "vae", None)), \
             patch.object(provenance.comfy.utils, "load_torch_file", return_value=({"weights": 1}, {"meta": 1})), \
             patch.object(provenance.comfy.sd, "load_lora_for_models", side_effect=lambda m, c, *args, **kwargs: (m + "L", c + "L")) as apply:
            self.assertEqual(provenance.reconstruct({**CHAIN, "loras": items}), ("modelLL", "clipLL", "vae"))
            self.assertEqual([(call.args[3], call.args[4]) for call in apply.call_args_list], [(-1, 0.3), (2, -0.7)])

    def test_model_only_reconstruction_skips_clip_only_weights(self):
        with patch.object(provenance, "resolve_source", side_effect=lambda kind, name: name), \
             patch.object(provenance.comfy.sd, "load_checkpoint_guess_config", return_value=("model", None, None, None)), \
             patch.object(provenance.comfy.utils, "load_torch_file") as load:
            result = provenance.reconstruct({**CHAIN, "loras": [lora(model=0, clip=0.5)]}, output_clip=False, output_vae=False)
            self.assertEqual(result, ("model", None, None))
            load.assert_not_called()

    def test_source_dtypes_capture_and_reconstruct(self):
        model = Mock()
        model.model_dtype.return_value = torch.float8_e4m3fn
        clip = types.SimpleNamespace(cond_stage_model=types.SimpleNamespace(dtypes={torch.float32}))
        chain = provenance.capture_dtypes(CHAIN, model, clip, types.SimpleNamespace(vae_dtype=torch.float32))
        self.assertEqual(chain["load_dtypes"], {"model": "float8_e4m3fn", "clip": "float32", "vae": "float32"})
        with patch.object(provenance, "resolve_source", return_value="checkpoint"), \
             patch.object(provenance.comfy.sd, "load_checkpoint_guess_config", return_value=("model", "clip", "vae", None)) as load:
            provenance.reconstruct(chain, output_vae=False)
        self.assertEqual(load.call_args.kwargs["model_options"]["dtype"], torch.float8_e4m3fn)
        self.assertEqual(load.call_args.kwargs["te_model_options"]["dtype"], torch.float32)

    def test_source_vae_uses_recorded_dtype_and_native_conversion(self):
        weight = torch.tensor([1.0001], dtype=torch.float32)
        state = {"first_stage_model.weight": weight, "model.diffusion_model.weight": torch.ones(1)}
        config = types.SimpleNamespace(vae_key_prefix=["first_stage_model."], process_vae_state_dict=lambda weights: weights)
        with patch.object(provenance.comfy.sd, "VAE", return_value="vae") as load:
            self.assertEqual(provenance.source_vae(state, config, {"source": "checkpoint"}, "float32"), "vae")
        self.assertEqual(load.call_args.kwargs["dtype"], torch.float32)
        self.assertEqual(set(load.call_args.kwargs["sd"]), {"weight"})
        self.assertIs(load.call_args.kwargs["sd"]["weight"], weight)
        self.assertIn("model.diffusion_model.weight", state)


class StorageTests(unittest.TestCase):
    def setUp(self):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=TEST_ROOT)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "package"
        self.staging = Path(self.tmp.name) / "staging"
        self.staging.mkdir()

    def publish(self, size=(1024, 1024), precision="fp16", value=b"engine", chain=CHAIN):
        candidate = self.staging / "candidate.engine"
        candidate.write_bytes(value)
        manifest.publish_engine(self.root, {**chain, "load_dtypes": chain.get("load_dtypes", SOURCE["load_dtypes"])}, candidate, size, precision, REQ, self.staging)
        # Backups are per-build scratch files.
        for name in ("previous.engine", "previous.json"):
            (self.staging / name).unlink(missing_ok=True)

    def test_first_multiple_and_replace(self):
        self.publish()
        self.publish((1024, 1536))
        self.publish(precision="bf16", value=b"new")
        loaded = manifest.load_manifest(self.root)
        self.assertEqual(len(loaded.engines), 2)
        spec = next(e for e in loaded.engines if e.image_size == (1024, 1024))
        self.assertEqual(spec.path.name, "base_1024x1024.engine")
        self.assertEqual(spec.precision, "bf16")
        self.assertEqual(spec.path.read_bytes(), b"new")
        data = manifest.read_manifest(self.root)
        self.assertEqual(set(data), {"source", "engines"})
        self.assertEqual(set(data["engines"][0]), {"path", "image_size", "precision", "requirements"})
        self.assertEqual(set(p.name for p in self.root.iterdir()), {"manifest.json", "engines"})

    def test_legacy_format_version_manifest_still_loads(self):
        self.publish()
        data = manifest.read_manifest(self.root)
        data["format_version"] = 3
        (self.root / "manifest.json").write_text(json.dumps(data))
        loaded = manifest.load_manifest(self.root)
        self.assertEqual(len(loaded.engines), 1)

    def test_rollback_manifest_failure(self):
        self.publish(value=b"old")
        old_manifest = (self.root / "manifest.json").read_bytes()
        replace = os.replace
        def fail_manifest(src, dst):
            if Path(src).name == "candidate.json":
                raise OSError("injected failure")
            return replace(src, dst)
        with patch("os.replace", side_effect=fail_manifest), self.assertRaisesRegex(OSError, "injected failure"):
            self.publish(precision="fp32", value=b"broken")
        self.assertEqual((self.root / "manifest.json").read_bytes(), old_manifest)
        self.assertEqual(manifest.load_manifest(self.root).engines[0].path.read_bytes(), b"old")

    def test_failed_first_publish(self):
        with patch("os.replace", side_effect=OSError("failure")), self.assertRaises(OSError):
            self.publish()
        self.assertFalse(self.root.exists())

    def test_rollback_after_engine_replacement(self):
        self.publish(value=b"old")
        replace = os.replace
        def fail_after_engine(src, dst):
            replace(src, dst)
            if Path(src).name == "candidate.engine":
                raise OSError("failure after engine rename")
        with patch("os.replace", side_effect=fail_after_engine), self.assertRaisesRegex(OSError, "after engine"):
            self.publish(precision="bf16", value=b"broken")
        loaded = manifest.load_manifest(self.root)
        self.assertEqual(loaded.engines[0].precision, "fp16")
        self.assertEqual(loaded.engines[0].path.read_bytes(), b"old")

    def test_chain_collision(self):
        self.publish()
        changed_dtypes = {**SOURCE, "load_dtypes": {"model": "float16", "clip": "float32", "vae": "float32"}}
        for other in ({**CHAIN, "loras": [lora()]}, changed_dtypes):
            with self.subTest(other=other), self.assertRaisesRegex(manifest.ManifestError, "collision"):
                self.publish(chain=other)
        self.assertEqual(len(manifest.load_manifest(self.root).engines), 1)

    def test_source_dtypes_required_in_manifest(self):
        self.publish()
        data = manifest.read_manifest(self.root)
        del data["source"]["load_dtypes"]
        (self.root / "manifest.json").write_text(json.dumps(data))
        with self.assertRaisesRegex(manifest.ManifestError, "dtype provenance"):
            manifest.load_manifest(self.root)

    def test_concurrent_writer(self):
        with manifest.package_lock(self.root):
            with self.assertRaisesRegex(manifest.ManifestError, "busy"):
                self.publish()

    def test_duplicate_resolution(self):
        self.publish()
        data = manifest.read_manifest(self.root)
        data["engines"].append(data["engines"][0])
        (self.root / "manifest.json").write_text(json.dumps(data))
        with self.assertRaisesRegex(manifest.ManifestError, "duplicate"):
            manifest.load_manifest(self.root)

    def test_path_escape(self):
        self.publish()
        data = manifest.read_manifest(self.root)
        data["engines"][0]["path"] = "../outside.engine"
        (self.root / "manifest.json").write_text(json.dumps(data))
        with self.assertRaisesRegex(manifest.ManifestError, "unsafe"):
            manifest.load_manifest(self.root)

        self.publish()
        engine = manifest.load_manifest(self.root).engines[0].path
        outside = self.staging / "outside.engine"
        outside.write_bytes(b"outside")
        engine.unlink()
        engine.symlink_to(outside)
        with self.assertRaisesRegex(manifest.ManifestError, "unsafe"):
            manifest.load_manifest(self.root)

    def test_invalid_manifest_structures(self):
        self.root.mkdir()
        for data in ([], None, {"source": SOURCE, "engines": None},
                     {"source": SOURCE, "engines": [None]}):
            with self.subTest(data=data):
                (self.root / "manifest.json").write_text(json.dumps(data))
                with self.assertRaises(manifest.ManifestError):
                    manifest.load_manifest(self.root)

    def test_missing_engine(self):
        self.publish()
        manifest.load_manifest(self.root).engines[0].path.unlink()
        with self.assertRaisesRegex(manifest.ManifestError, "Missing"):
            manifest.load_manifest(self.root)

    def test_loader_cache_changes_on_rebuild(self):
        self.publish()
        with patch.object(loader, "_resolve_package", return_value=self.root):
            before = loader.LoadTensorRTEngine.IS_CHANGED("package")
            self.publish(value=b"replaced", precision="fp32")
            self.assertNotEqual(before, loader.LoadTensorRTEngine.IS_CHANGED("package"))

    def test_failed_generation_preserves_package_and_cleans_all_artifacts(self):
        self.publish(value=b"working")
        previous = (self.root / "manifest.json").read_bytes()
        patcher = Mock()
        exported = Mock()
        ram = self.staging / "ram"
        ram.mkdir()

        for keep_in_ram in (False, True):
            for failure in ("materialize", "load", "export", "unload", "build", "publish", "cancel"):
                scratch = self.staging / f"{failure}-{keep_in_ram}"
                unloaded = []

                def export_onnx(unet, output, *args):
                    self.assertEqual(output.parent.parent, ram if keep_in_ram else scratch)
                    output.write_bytes(b"temporary graph")
                    output.with_suffix(".data").write_bytes(b"temporary weights")
                    if failure == "export":
                        raise RuntimeError("injected export failure")
                    if failure == "cancel":
                        raise KeyboardInterrupt("injected cancel failure")
                    return output

                def unload(model):
                    unloaded.append(model)
                    if failure == "unload" and len(unloaded) == 1:
                        raise RuntimeError("injected unload failure")

                def build(onnx, candidate, *args):
                    self.assertEqual(candidate.parent.parent, self.root.parent)
                    candidate.write_bytes(b"candidate engine")
                    if failure == "build":
                        raise RuntimeError("injected build failure")
                    return REQ

                exception = KeyboardInterrupt if failure == "cancel" else manifest.ManifestError
                with self.subTest(failure=failure, ram=keep_in_ram), \
                     patch.object(exporter, "_PACKAGE_ROOT", self.root.parent), \
                     patch.object(exporter, "_RAM_ROOT", ram), \
                     patch.object(exporter, "validate_precision"), \
                     patch.object(exporter, "recover_chain", return_value=CHAIN), \
                     patch.object(exporter, "capture_dtypes", return_value=SOURCE), \
                     patch.object(exporter, "materialize_unet", return_value=exported,
                                  side_effect=RuntimeError("injected materialize failure") if failure == "materialize" else None), \
                     patch.object(exporter, "_export_onnx", side_effect=export_onnx), \
                     patch.object(exporter, "_build_engine", side_effect=build), \
                     patch.object(exporter, "publish_engine", side_effect=RuntimeError("injected publish failure")), \
                     patch.object(exporter.comfy.model_management, "load_models_gpu",
                                  side_effect=RuntimeError("injected load failure") if failure == "load" else None), \
                     patch.object(exporter.comfy.model_management, "unload_model_and_clones", side_effect=unload), \
                     patch.object(torch.cuda, "empty_cache"), \
                     self.assertRaisesRegex(exception, f"injected {failure} failure"):
                    exporter.ExportTensorRTPackage().convert(
                        patcher, types.SimpleNamespace(patcher=patcher), types.SimpleNamespace(patcher=patcher),
                        1024, 1024, 154, 77, 256, 0, package_name=self.root.name, intermediate_directory=str(scratch),
                        keep_intermediates_in_ram=keep_in_ram,
                    )
                self.assertEqual((self.root / "manifest.json").read_bytes(), previous)
                self.assertEqual(manifest.load_manifest(self.root).engines[0].path.read_bytes(), b"working")
                if keep_in_ram:
                    self.assertFalse(scratch.exists())
                else:
                    self.assertEqual(list(scratch.iterdir()), [])
                self.assertEqual(list(ram.iterdir()), [])
                self.assertEqual(list(self.root.parent.glob(".publish-*")), [])

    def test_export_storage_paths_and_atomic_publication(self):
        patcher = Mock()
        ram = self.staging / "ram"
        ram.mkdir()
        paths = [(False, "", self.root.parent / "tmp"),
                 (False, str(self.staging / "disk"), self.staging / "disk"),
                 (False, "relative", self.staging / "relative"),
                 (True, str(self.staging / "unused"), ram),
                 (True, "\0ignored", ram)]
        for keep_in_ram, directory, expected in paths:
            exported = Mock()
            observed = []

            def export_onnx(unet, output, *args):
                self.assertEqual(output.parent.parent, ram if keep_in_ram else expected)
                output.write_bytes(b"graph")
                output.with_suffix(".data").write_bytes(b"weights")
                observed.append(output.parent)
                return output

            def build(onnx, candidate, *args):
                self.assertTrue(onnx.is_file())
                self.assertEqual(candidate.parent.parent, self.root.parent)
                candidate.write_bytes(b"new engine")
                return REQ

            with self.subTest(ram=keep_in_ram, directory=directory), \
                 patch.object(exporter, "_PACKAGE_ROOT", self.root.parent), \
                 patch.object(exporter, "_RAM_ROOT", ram), \
                 patch.object(exporter.folder_paths, "base_path", str(self.staging)), \
                 patch.object(exporter, "validate_precision"), \
                 patch.object(exporter, "recover_chain", return_value=CHAIN), \
                 patch.object(exporter, "capture_dtypes", return_value=SOURCE), \
                 patch.object(exporter, "materialize_unet", return_value=exported), \
                 patch.object(exporter, "_export_onnx", side_effect=export_onnx), \
                 patch.object(exporter, "_build_engine", side_effect=build), \
                 patch.object(exporter.comfy.model_management, "load_models_gpu"), \
                 patch.object(exporter.comfy.model_management, "unload_model_and_clones"), \
                 patch.object(torch.cuda, "empty_cache"):
                exporter.ExportTensorRTPackage().convert(
                    patcher, types.SimpleNamespace(patcher=patcher), types.SimpleNamespace(patcher=patcher),
                    1024, 1024, 154, 77, 256, 0, package_name=self.root.name,
                    intermediate_directory=directory, keep_intermediates_in_ram=keep_in_ram,
                )
            self.assertEqual(manifest.load_manifest(self.root).engines[0].path.read_bytes(), b"new engine")
            self.assertTrue(all(not path.exists() for path in observed))
            self.assertEqual(list(expected.iterdir()), [])
            self.assertEqual(list(ram.iterdir()), [])
            self.assertEqual(list(self.root.parent.glob(".publish-*")), [])
            self.assertFalse((self.staging / "unused").exists())

    def test_unavailable_ram_rejects_api_requests_without_creating_disk_intermediates(self):
        patcher = Mock()
        ignored = self.staging / "ignored"
        with patch.object(exporter, "_PACKAGE_ROOT", self.root.parent), \
             patch.object(exporter, "_RAM_ROOT", self.staging / "missing-ram"), \
             patch.object(exporter, "validate_precision"), \
             patch.object(exporter, "recover_chain", return_value=CHAIN), \
             patch.object(exporter, "capture_dtypes", return_value=SOURCE), \
             patch.object(exporter, "materialize_unet") as materialize, \
             self.assertRaisesRegex(manifest.ManifestError, "RAM intermediates are unavailable"):
            exporter.ExportTensorRTPackage().convert(
                patcher, types.SimpleNamespace(patcher=patcher), types.SimpleNamespace(patcher=patcher),
                64, 64, 154, 77, 64, 0, keep_intermediates_in_ram=True, intermediate_directory=str(ignored),
            )
        materialize.assert_not_called()
        self.assertFalse(ignored.exists())


class SwitcherTests(unittest.TestCase):
    def test_any_type_validation(self):
        for kind in ("IMAGE", "LATENT", "STRING", "INT", "FLOAT", "CUSTOM"):
            self.assertTrue(validate_node_input(kind, loader.ModelSwitcher.INPUT_TYPES()["required"]["trigger"][0]))
        self.assertEqual(tuple(loader.ModelSwitcher.RETURN_TYPES), ("MODEL",))

    def test_scheduler_dependency(self):
        class Source:
            @classmethod
            def INPUT_TYPES(cls):
                return {"required": {}}
        class Sort(TopologicalSort):
            def is_cached(self, unique_id):
                return False
        with patch.dict(nodes.NODE_CLASS_MAPPINGS, {"ModelSwitcher": loader.ModelSwitcher, "Source": Source}):
            prompt = DynamicPrompt({"switch": {"class_type": "ModelSwitcher", "inputs": {"trigger": ["trigger", 0], "engine_model": ["model", 0]}},
                                    "trigger": {"class_type": "Source", "inputs": {}}, "model": {"class_type": "Source", "inputs": {}}})
            sort = Sort(prompt)
            sort.add_node("switch")
            self.assertEqual(sort.blockCount["switch"], 2)
            self.assertIn("switch", sort.blocking["trigger"])
            self.assertNotIn("lazy", loader.ModelSwitcher.INPUT_TYPES()["required"]["trigger"][1])

    def test_release_before_reconstruct_and_repeated(self):
        unet = Mock(spec=loader.TensorRTUNet)
        unet.package = types.SimpleNamespace(chain=SOURCE, root=Path("package"))
        engine_model = Mock()
        engine_model.get_model_object.return_value = unet
        events = []
        unet.release.side_effect = lambda: events.append("release")
        def rebuild(*args, **kwargs):
            events.append("rebuild")
            return "normal", None, None
        with patch.object(loader, "load_manifest", return_value=unet.package), patch.object(loader.comfy.model_management, "unload_model_and_clones", side_effect=lambda m: events.append("unload")), patch.object(loader, "reconstruct", side_effect=rebuild):
            for trigger in (torch.empty(1, 2, 2, 3), {"samples": torch.empty(1)}, "ready", 1, 1.5):
                result = loader.ModelSwitcher.execute(trigger, engine_model)
                self.assertEqual(result.result, ("normal",))
                self.assertEqual(events[-3:], ["release", "unload", "rebuild"])

    def test_changed_package_source_rejected(self):
        unet = Mock(spec=loader.TensorRTUNet)
        unet.package = types.SimpleNamespace(chain=SOURCE, root=Path("package"))
        engine_model = Mock()
        engine_model.get_model_object.return_value = unet
        changed = types.SimpleNamespace(chain={**SOURCE, "base_model": "other.safetensors"})
        with patch.object(loader, "load_manifest", return_value=changed), self.assertRaisesRegex(manifest.ManifestError, "source changed"):
            loader.ModelSwitcher.execute("ready", engine_model)
        unet.release.assert_not_called()

    def test_wrong_model(self):
        model = Mock()
        model.get_model_object.return_value = object()
        with self.assertRaisesRegex(manifest.ManifestError, "Connect the MODEL"):
            loader.ModelSwitcher.execute("ready", model)


class PrecisionTests(unittest.TestCase):
    def test_choices(self):
        self.assertEqual(manifest.PRECISIONS, ("fp32", "fp16", "bf16"))
        self.assertEqual(set(exporter.DTYPES), set(manifest.PRECISIONS))
        self.assertEqual(exporter.ExportTensorRTPackage.INPUT_TYPES()["optional"]["precision"][0], list(manifest.PRECISIONS))
        self.assertEqual(exporter.ExportTensorRTPackage.INPUT_TYPES()["optional"]["package_name"][1]["default"], "")
        options = exporter.ExportTensorRTPackage.INPUT_TYPES()["optional"]
        self.assertFalse(options["keep_intermediates_in_ram"][1]["default"])
        self.assertEqual(Path(options["intermediate_directory"][1]["default"]), exporter._PACKAGE_ROOT / "tmp")
        self.assertEqual(options["batch_size"][0], "INT")
        self.assertEqual(options["batch_size"][1]["default"], 1)
        self.assertEqual(options["batch_size"][1]["min"], 1)

    def test_ram_control_is_locked_when_shared_memory_is_unavailable(self):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            ram = Path(temporary) / "ram"
            with patch.object(exporter, "_RAM_ROOT", ram):
                self.assertTrue(exporter.ExportTensorRTPackage.INPUT_TYPES()["optional"]["keep_intermediates_in_ram"][1]["read_only"])
                ram.mkdir()
                self.assertFalse(exporter.ExportTensorRTPackage.INPUT_TYPES()["optional"]["keep_intermediates_in_ram"][1]["read_only"])
                with patch.object(exporter.os, "access", return_value=False):
                    self.assertTrue(exporter.ExportTensorRTPackage.INPUT_TYPES()["optional"]["keep_intermediates_in_ram"][1]["read_only"])

    def test_unsupported_precision(self):
        with self.assertRaisesRegex(manifest.ManifestError, "Unknown precision"):
            exporter.validate_precision("int8")

    def test_unsupported_hardware(self):
        with patch.object(torch.cuda, "is_available", return_value=True), patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)), patch.object(torch.cuda, "get_device_name", return_value="Turing"):
            with self.assertRaisesRegex(manifest.ManifestError, "requires SM"):
                exporter.validate_precision("bf16")


class MemoryTests(unittest.TestCase):
    def test_patcher_returns_torch_cache_to_cuda_before_sampling(self):
        base = torch.nn.Module()
        base.diffusion_model = torch.nn.Module()
        patcher = loader.TensorRTModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
        events = []
        patcher.add_callback(loader.comfy.patcher_extension.CallbacksMP.ON_PRE_RUN,
                             lambda p: events.append("callback"))
        with patch.object(loader.comfy.model_management, "soft_empty_cache", side_effect=lambda: events.append("cache")):
            for _ in range(2):
                patcher.pre_run()
        self.assertEqual(events, ["callback", "cache", "callback", "cache"])

    def test_failed_export_does_not_retain_merged_weights_in_traceback(self):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        references = []

        def materialize(model, precision):
            unet = torch.nn.Linear(2, 2)
            references.extend((weakref.ref(unet), weakref.ref(unet.weight)))
            return types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=unet))

        def fail_export(unet, output, *args):
            output.write_bytes(b"graph")
            raise RuntimeError("injected export failure")

        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            base = Path(temporary)
            ram = base / "ram"
            ram.mkdir()
            patcher = Mock()
            with patch.object(exporter, "_PACKAGE_ROOT", base / "packages"), \
                 patch.object(exporter, "_RAM_ROOT", ram), \
                 patch.object(exporter, "validate_precision"), \
                 patch.object(exporter, "recover_chain", return_value=CHAIN), \
                 patch.object(exporter, "capture_dtypes", return_value=SOURCE), \
                 patch.object(exporter, "materialize_unet", new=materialize), \
                 patch.object(exporter, "_export_onnx", new=fail_export), \
                 patch.object(exporter.comfy.model_management, "load_models_gpu", new=lambda *a, **kw: None), \
                 patch.object(exporter.comfy.model_management, "unload_model_and_clones", new=lambda *a: None), \
                 patch.object(torch.cuda, "empty_cache"), \
                 self.assertRaisesRegex(manifest.ManifestError, "injected export failure") as caught:
                exporter.ExportTensorRTPackage().convert(
                    patcher, types.SimpleNamespace(patcher=patcher), types.SimpleNamespace(patcher=patcher),
                    64, 64, 154, 77, 64, 0, keep_intermediates_in_ram=True, intermediate_directory="\0ignored",
                )
            self.assertIsNotNone(caught.exception.__context__)
            self.assertTrue(all(reference() is None for reference in references))
            self.assertEqual(list(ram.iterdir()), [])

    def test_failed_context_does_not_retain_engine_in_traceback(self):
        runtime = importlib.import_module("trtnodes.runtime")
        references = []
        class Engine:
            def create_execution_context(self):
                return None
        class Runtime:
            def deserialize_cuda_engine(self, data):
                engine = Engine()
                references.append(weakref.ref(engine))
                return engine
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            root = Path(temporary)
            engine = root / "candidate.engine"
            engine.write_bytes(b"engine")
            unet = runtime.TensorRTUNet.__new__(runtime.TensorRTUNet)
            torch.nn.Module.__init__(unet)
            unet._active_key = unet._loaded = None
            unet._runtime = Runtime()
            unet._package = types.SimpleNamespace(root=root)
            unet._trt = None
            unet._check_compatibility = lambda spec: None
            spec = types.SimpleNamespace(path=engine, spatial_shape=(4, 8, 8))
            with patch.object(runtime, "validate_interface", new=lambda engine, trt, shape: ((77, 77, 154), 1, {})):
                try:
                    unet._engine_for(spec)
                except RuntimeError as exc:
                    self.assertIn("execution context", str(exc))
                    self.assertIsNone(references[0]())
                    self.assertIsNone(unet._runtime)
                else:
                    self.fail("Expected context creation to fail")

    def test_source_offloaded_after_materialization_before_export_copy(self):
        model = Mock()
        model.model.model_config = object.__new__(exporter.comfy.supported_models.SDXL)
        events = []
        exported = types.SimpleNamespace(model=types.SimpleNamespace(diffusion_model=torch.nn.Linear(2, 2)))

        def load_copy(state, **kwargs):
            self.assertEqual(state["weight"].device.type, "cpu")
            self.assertEqual(state["weight"].dtype, torch.float16)
            self.assertEqual(state["step"].dtype, torch.int64)
            self.assertFalse(state["weight"].requires_grad)
            events.append("copy")
            return exported

        model.model_state_dict_for_saving.side_effect = lambda *args: (
            events.append("materialize") or {"weight": torch.ones(2, requires_grad=True), "step": torch.tensor([1], dtype=torch.int64)})
        with patch.object(exporter.comfy.model_management, "load_models_gpu", side_effect=lambda models: events.append("load")), \
             patch.object(exporter.comfy.model_management, "unload_model_and_clones", side_effect=lambda source: events.append("offload")) as offload, \
             patch.object(exporter.comfy.sd, "load_diffusion_model_state_dict", side_effect=load_copy):
            self.assertIs(exporter.materialize_unet(model, "fp16"), exported)
        offload.assert_called_once_with(model)
        self.assertEqual(events, ["load", "materialize", "offload", "copy"])
        self.assertEqual(exported.model.diffusion_model.weight.dtype, torch.float16)

    def test_convert_unloads_all_models_before_export_and_build(self):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            base = Path(temporary)
            patcher = Mock()
            events = []

            def export_onnx(unet, output, *args):
                events.append("export")
                output.write_bytes(b"graph")
                return output

            def build(onnx, candidate, *args):
                events.append("build")
                candidate.write_bytes(b"engine")
                return REQ

            with patch.object(exporter, "_PACKAGE_ROOT", base / "packages"), \
                 patch.object(exporter, "validate_precision"), \
                 patch.object(exporter, "recover_chain", return_value=CHAIN), \
                 patch.object(exporter, "capture_dtypes", return_value=SOURCE), \
                 patch.object(exporter, "materialize_unet", side_effect=lambda *a: (events.append("materialize") or Mock())), \
                 patch.object(exporter, "_export_onnx", side_effect=export_onnx), \
                 patch.object(exporter, "_build_engine", side_effect=build), \
                 patch.object(exporter.comfy.model_management, "unload_all_models", side_effect=lambda: events.append("unload_all")), \
                 patch.object(exporter.comfy.model_management, "soft_empty_cache", side_effect=lambda: events.append("empty_cache")), \
                 patch.object(exporter.comfy.model_management, "load_models_gpu", side_effect=lambda *a, **kw: events.append("load_exported")), \
                 patch.object(exporter.comfy.model_management, "unload_model_and_clones", side_effect=lambda *a: events.append("unload_exported")):
                exporter.ExportTensorRTPackage().convert(
                    patcher, types.SimpleNamespace(patcher=patcher), types.SimpleNamespace(patcher=patcher),
                    64, 64, 154, 77, 64, 0, package_name="pkg",
                )
            self.assertEqual(events, [
                "materialize", "unload_all", "empty_cache", "load_exported",
                "export", "unload_exported", "unload_all", "empty_cache",
                "build", "empty_cache",
            ])

    def test_patcher_accounts_for_engine_and_releases_it(self):
        class Engine(torch.nn.Module):
            def __init__(self, path):
                super().__init__()
                self.package = types.SimpleNamespace(engines=[types.SimpleNamespace(path=path)])
                self.resident = 512

            def resident_memory(self):
                return self.resident

            def release(self):
                self.resident = 0

        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            path = Path(temporary) / "model.engine"
            path.write_bytes(b"plan")
            base = torch.nn.Module()
            base.diffusion_model = Engine(path)
            patcher = loader.TensorRTModelPatcher(base, torch.device("cpu"), torch.device("cpu"))
            self.assertEqual(patcher.loaded_size(), 512)
            self.assertGreaterEqual(patcher.model_size(), patcher.loaded_size())
            clone = patcher.clone()
            self.assertEqual(clone.loaded_size(), 512)
            self.assertEqual(patcher.partially_unload(torch.device("cpu"), 256), 512)
            self.assertEqual(clone.loaded_size(), 0)
            del clone, patcher


class BatchSizeTests(unittest.TestCase):
    def test_convert_forwards_batch_size_to_export_and_build(self):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            base = Path(temporary)
            patcher = Mock()
            exported = Mock()
            observed = {}

            def export_onnx(unet, output, width, height, context_length, precision, batch_size=1):
                observed["export_batch"] = batch_size
                output.write_bytes(b"graph")
                return output

            def build(onnx, candidate, workspace_mib, context_profile, latent_shape, level, precision, timing_cache_dir=None):
                observed["build_latent_shape"] = latent_shape
                observed["timing_cache_dir"] = timing_cache_dir
                candidate.write_bytes(b"engine")
                return REQ

            with patch.object(exporter, "_PACKAGE_ROOT", base / "packages"), \
                 patch.object(exporter, "validate_precision"), \
                 patch.object(exporter, "recover_chain", return_value=CHAIN), \
                 patch.object(exporter, "capture_dtypes", return_value=SOURCE), \
                 patch.object(exporter, "materialize_unet", return_value=exported), \
                 patch.object(exporter, "_export_onnx", side_effect=export_onnx), \
                 patch.object(exporter, "_build_engine", side_effect=build), \
                 patch.object(exporter.comfy.model_management, "load_models_gpu"), \
                 patch.object(exporter.comfy.model_management, "unload_model_and_clones"), \
                 patch.object(torch.cuda, "empty_cache"):
                ui = exporter.ExportTensorRTPackage().convert(
                    patcher, types.SimpleNamespace(patcher=patcher), types.SimpleNamespace(patcher=patcher),
                    1024, 1536, 462, 308, 1024, 3, package_name="pkg", batch_size=2,
                )
            self.assertEqual(observed["export_batch"], 2)
            self.assertEqual(observed["build_latent_shape"], (2, 4, 192, 128))
            self.assertEqual(observed["timing_cache_dir"], base / "packages" / ".timing_cache")
            self.assertIn("batch_size=2", ui["ui"]["text"][0])

    def test_convert_rejects_invalid_batch_size(self):
        patcher = Mock()
        for invalid in (0, -1, True, 1.5):
            with self.subTest(batch_size=invalid), \
                 patch.object(exporter, "validate_precision"), \
                 patch.object(exporter, "materialize_unet") as materialize, \
                 self.assertRaisesRegex(manifest.ManifestError, "Batch size"):
                exporter.ExportTensorRTPackage().convert(
                    patcher, types.SimpleNamespace(patcher=patcher), types.SimpleNamespace(patcher=patcher),
                    1024, 1024, 154, 77, 256, 0, batch_size=invalid,
                )
            materialize.assert_not_called()

    def test_validate_interface_batch_size_checks(self):
        runtime = importlib.import_module("trtnodes.runtime")
        trt = types.SimpleNamespace(
            DataType=types.SimpleNamespace(FLOAT="f32", HALF="f16", BF16="bf16"),
            TensorIOMode=types.SimpleNamespace(INPUT="in", OUTPUT="out"),
            TensorLocation=types.SimpleNamespace(DEVICE="dev"),
            TensorFormat=types.SimpleNamespace(LINEAR="lin"),
        )

        def make_engine(latent_batch=2, timestep_batch=2, context_batch=2, adm_batch=2, out_batch=2, profile_batch=2):
            shapes = {
                "latent": (latent_batch, 4, 8, 8),
                "timestep": (timestep_batch,),
                "context": (context_batch, -1, 2048),
                "adm": (adm_batch, 2816),
                "noise_pred": (out_batch, 4, 8, 8),
            }
            names = list(shapes)

            class StubEngine:
                num_io_tensors = len(names)
                num_optimization_profiles = 1

                def get_tensor_name(self, idx):
                    return names[idx]

                def get_tensor_shape(self, name):
                    return shapes[name]

                def get_tensor_mode(self, name):
                    return trt.TensorIOMode.OUTPUT if name == "noise_pred" else trt.TensorIOMode.INPUT

                def get_tensor_location(self, name):
                    return trt.TensorLocation.DEVICE

                def get_tensor_format(self, name):
                    return trt.TensorFormat.LINEAR

                def get_tensor_dtype(self, name):
                    return trt.DataType.HALF

                def get_tensor_profile_shape(self, name, profile_idx):
                    return [(profile_batch, 77, 2048), (profile_batch, 154, 2048), (profile_batch, 308, 2048)]

            return StubEngine()

        profile, batch_size, dtypes = runtime.validate_interface(make_engine(), trt, (4, 8, 8), batch_size=2)
        self.assertEqual((profile, batch_size), ((77, 154, 308), 2))
        self.assertEqual(dtypes["latent"], torch.float16)
        profile, batch_size, _ = runtime.validate_interface(make_engine(), trt, (4, 8, 8))
        self.assertEqual((profile, batch_size), ((77, 154, 308), 2))

        with self.assertRaisesRegex(manifest.ManifestError, "Invalid TensorRT interface for latent"):
            runtime.validate_interface(make_engine(), trt, (4, 8, 8), batch_size=1)
        for field in ("timestep_batch", "context_batch", "adm_batch", "out_batch"):
            with self.subTest(mismatch=field), self.assertRaisesRegex(manifest.ManifestError, "Invalid TensorRT interface"):
                runtime.validate_interface(make_engine(**{field: 1}), trt, (4, 8, 8))
        with self.assertRaisesRegex(manifest.ManifestError, "dynamic context profile"):
            runtime.validate_interface(make_engine(profile_batch=1), trt, (4, 8, 8))
        for bad_batch in (-1, 0):
            with self.subTest(bad_batch=bad_batch), self.assertRaisesRegex(manifest.ManifestError, "Invalid TensorRT interface for latent"):
                runtime.validate_interface(make_engine(latent_batch=bad_batch), trt, (4, 8, 8))

    def test_runtime_batch_adaptation_and_validation(self):
        runtime = importlib.import_module("trtnodes.runtime")
        unet = runtime.TensorRTUNet.__new__(runtime.TensorRTUNet)
        torch.nn.Module.__init__(unet)
        unet.device = torch.device("cpu")
        unet._lock = contextlib.nullcontext()

        for engine_batch in (1, 2, 3, 4):
            loaded = types.SimpleNamespace(batch_size=engine_batch)
            for batch in (1, 2, 3, 4, 5):
                calls = []
                x = torch.arange(batch * 4 * 2 * 2, dtype=torch.float32).reshape(batch, 4, 2, 2)
                timesteps = torch.arange(batch, dtype=torch.float32) + 10.0
                context = torch.arange(batch * 3 * 2048, dtype=torch.float32).reshape(batch, 3, 2048) * 0.001
                adm = torch.arange(batch * 2816, dtype=torch.float32).reshape(batch, 2816) * 0.001

                def fake_execute(spec, eng, bx, bt, bc, by):
                    calls.append(tuple(bx.shape))
                    self.assertEqual(bx.shape[0], engine_batch)
                    self.assertEqual(bt.shape[0], engine_batch)
                    self.assertEqual(bc.shape[0], engine_batch)
                    self.assertEqual(by.shape[0], engine_batch)
                    return bx + bt.reshape(-1, 1, 1, 1) + bc.mean((1, 2)).reshape(-1, 1, 1, 1) + by.mean(1).reshape(-1, 1, 1, 1)

                expected = x + timesteps.reshape(-1, 1, 1, 1) + context.mean((1, 2)).reshape(-1, 1, 1, 1) + adm.mean(1).reshape(-1, 1, 1, 1)
                with self.subTest(engine_batch=engine_batch, batch=batch), \
                     patch.object(unet, "_spec_for", return_value="spec"), \
                     patch.object(unet, "_engine_for", return_value=loaded), \
                     patch.object(unet, "_execute", side_effect=fake_execute), \
                     patch.object(runtime.torch.cuda, "device", return_value=contextlib.nullcontext()):
                    out = unet.forward(x, timesteps, context=context, y=adm)
                expected_calls = (batch + engine_batch - 1) // engine_batch
                self.assertEqual(len(calls), expected_calls)
                self.assertEqual(tuple(out.shape), tuple(x.shape))
                torch.testing.assert_close(out, expected)

        with self.assertRaisesRegex(RuntimeError, "matching positive batch sizes"):
            unet.forward(torch.randn(2, 4, 2, 2), torch.randn(1), context=torch.randn(2, 3, 2048), y=torch.randn(2, 2816))

    def test_progress_monitor_reports_monotonic_progress_and_cancels(self):
        class BaseMonitor:
            pass

        stub_trt = types.SimpleNamespace(IProgressMonitor=BaseMonitor)
        updates = []
        bar = types.SimpleNamespace(update_absolute=lambda value, total: updates.append((value, total)))
        monitor = exporter._make_progress_monitor(stub_trt, bar)
        with patch.object(exporter.comfy.model_management, "processing_interrupted", return_value=False):
            monitor.phase_start("root", None, 2)
            monitor.phase_start("child", "root", 4)
            for step in range(4):
                self.assertTrue(monitor.step_complete("child", step))
            monitor.phase_finish("child")
            self.assertTrue(monitor.step_complete("root", 0))
            self.assertTrue(monitor.step_complete("root", 1))
            monitor.phase_finish("root")
        self.assertFalse(monitor.cancelled)
        self.assertEqual([v for v, _ in updates], sorted(v for v, _ in updates))
        self.assertEqual(updates[-1], (100, 100))

        cancel_monitor = exporter._make_progress_monitor(stub_trt, bar)
        with patch.object(exporter.comfy.model_management, "processing_interrupted", return_value=True):
            cancel_monitor.phase_start("root", None, 2)
            self.assertFalse(cancel_monitor.step_complete("root", 0))
        self.assertTrue(cancel_monitor.cancelled)

    def test_timing_cache_load_fallback_and_atomic_save(self):
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TEST_ROOT) as temporary:
            cache_dir = Path(temporary) / ".timing_cache"
            with patch.object(torch.cuda, "get_device_capability", return_value=(8, 9)), \
                 patch.object(torch.cuda, "get_device_name", return_value="RTX 4060 Laptop"):
                cache_path = exporter._timing_cache_path(cache_dir, "11.2.1.2", 1024, 3)
            self.assertEqual(cache_path.parent, cache_dir)
            self.assertIn("sm89", cache_path.name)
            self.assertIn("ws1024_opt3", cache_path.name)

            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_bytes(b"corrupt")
            received = []

            class StubConfig:
                def create_timing_cache(self, data):
                    received.append(data)
                    if data == b"corrupt":
                        raise RuntimeError("bad cache")
                    return types.SimpleNamespace(serialize=lambda: b"serialized-cache")

                def set_timing_cache(self, cache, ignore_mismatch):
                    self.cache = cache
                    return True

                def get_timing_cache(self):
                    return self.cache

            config = StubConfig()
            exporter._load_timing_cache(config, cache_path)
            self.assertEqual(received, [b"corrupt", b""])
            exporter._save_timing_cache(config, cache_path)
            self.assertEqual(cache_path.read_bytes(), b"serialized-cache")
            self.assertEqual(list(cache_dir.glob(".timing-*")), [])


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
