"""Export the materialized SDXL UNet; keep source reconstruction at the node boundary."""
from __future__ import annotations

from contextlib import ExitStack
import gc
import os
from pathlib import Path
import re
import tempfile
import traceback

import folder_paths
import torch
import comfy.model_management
import comfy.sd
import comfy.supported_models
import comfy.utils
from comfy.ldm.modules.attention import attention_pytorch

from .manifest import PRECISIONS, ManifestError, engine_name, package_lock, package_name as default_package_name, publish_engine, read_manifest, source_name
from .provenance import capture_dtypes, recover_chain


_CONTEXT_MIN = 77
_PACKAGE_ROOT = Path(folder_paths.models_dir) / "tensorrt"
_RAM_ROOT = Path("/dev/shm")
DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def ram_intermediates_available():
    return _RAM_ROOT.is_dir() and os.access(_RAM_ROOT, os.W_OK | os.X_OK)


def validate_precision(precision):
    try:
        import tensorrt as trt
    except ImportError as exc:
        raise ManifestError("Install TensorRT 11 Python bindings to export engines.") from exc
    if precision not in PRECISIONS:
        raise ManifestError(f"Unknown precision {precision!r}.")
    if int(trt.__version__.split(".")[0]) != 11:
        raise ManifestError(f"TensorRT 11.x is required; installed version is {trt.__version__}.")
    if not torch.cuda.is_available():
        raise ManifestError("TensorRT export requires CUDA.")
    capability = torch.cuda.get_device_capability()
    minimum = {"fp32": (7, 5), "fp16": (7, 5), "bf16": (8, 0)}[precision]
    if capability < minimum:
        raise ManifestError(f"{precision} requires SM {minimum}; GPU {torch.cuda.get_device_name()} is SM {capability}.")
    return trt


def _export_attention(_selected_backend, *args, **kwargs):
    return attention_pytorch(*args, **kwargs)


class _ExportUNet(torch.nn.Module):
    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, latent, timestep, context, adm):
        return self.unet(latent, timestep, context=context, y=adm,
                         transformer_options={"optimized_attention_override": _export_attention})


def materialize_unet(model, precision):
    if type(model.model.model_config) is not comfy.supported_models.SDXL:
        raise ManifestError("TensorRT export currently supports base SDXL UNets only.")
    dtype = DTYPES[precision]
    comfy.model_management.load_models_gpu([model])
    state = model.model_state_dict_for_saving(model.model.diffusion_model, "diffusion_model.")
    state = {
        name: value.detach().to(device="cpu", dtype=dtype if value.is_floating_point() else value.dtype).contiguous()
        for name, value in state.items()
    }
    comfy.model_management.unload_model_and_clones(model)
    exported = comfy.sd.load_diffusion_model_state_dict(
        state, model_options={"dtype": dtype}, disable_dynamic=True,
    )
    state.clear()
    del state
    if exported is None:
        raise ManifestError("Could not reconstruct the materialized SDXL UNet for export.")
    exported.model.diffusion_model.to(dtype=dtype)
    return exported


def _export_onnx(unet, output, width, height, context_length, precision, batch_size=1):
    dtype = DTYPES[precision]
    device = next(unet.parameters()).device
    wrapper = _ExportUNet(unet).eval()
    with torch.no_grad():
        latent = torch.randn((batch_size, 4, height // 8, width // 8), device=device, dtype=dtype)
        timestep = torch.full((batch_size,), 500.0, device=device, dtype=torch.float32)
        context = torch.randn((batch_size, context_length, 2048), device=device, dtype=dtype)
        adm = torch.randn((batch_size, 2816), device=device, dtype=dtype)
        torch.onnx.export(
            wrapper, (latent, timestep, context, adm), str(output),
            input_names=["latent", "timestep", "context", "adm"], output_names=["noise_pred"],
            opset_version=18, dynamo=False, external_data=True,
            dynamic_axes={"context": {1: "context_length"}}, do_constant_folding=True,
        )
    return output


def _make_progress_monitor(trt, progress_bar=None):
    class ProgressMonitor(trt.IProgressMonitor):
        def __init__(self):
            super().__init__()
            self.cancelled = False
            self._phases = {}
            self._percent = 0

        def _report(self, percent):
            percent = max(self._percent, min(100, int(percent)))
            if percent > self._percent:
                self._percent = percent
                if progress_bar is not None:
                    progress_bar.update_absolute(percent, 100)

        def _fraction(self, phase_name):
            chain = []
            current = phase_name
            seen = set()
            while current in self._phases and current not in seen:
                seen.add(current)
                parent, total, done = self._phases[current]
                chain.append((total, done))
                current = parent
            value = 0.0
            for total, done in chain:
                value = (done + value) / total
            return value

        def phase_start(self, phase_name, parent_phase, num_steps):
            self._phases[phase_name] = [parent_phase, max(int(num_steps), 1), 0]

        def step_complete(self, phase_name, step):
            if comfy.model_management.processing_interrupted():
                self.cancelled = True
                return False
            entry = self._phases.get(phase_name)
            if entry is not None:
                entry[2] = min(entry[1], max(entry[2], int(step) + 1))
                self._report(min(99, int(self._fraction(phase_name) * 100)))
            return True

        def phase_finish(self, phase_name):
            entry = self._phases.pop(phase_name, None)
            if entry is not None and entry[0] is None:
                self._report(100)

    return ProgressMonitor()


def _timing_cache_path(cache_dir, trt_version, workspace_mib, builder_optimization_level):
    major, minor = torch.cuda.get_device_capability()
    gpu = re.sub(r"[^a-zA-Z0-9_.-]+", "_", torch.cuda.get_device_name()).strip("._")[:60] or "gpu"
    cuda = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(torch.version.cuda or "unknown"))
    trt_tag = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(trt_version))
    return Path(cache_dir) / f"{gpu}_sm{major}{minor}_cu{cuda}_trt{trt_tag}_ws{workspace_mib}_opt{builder_optimization_level}.cache"


def _load_timing_cache(config, cache_path):
    data = b""
    if cache_path.is_file():
        try:
            data = cache_path.read_bytes()
        except OSError:
            data = b""
    try:
        cache = config.create_timing_cache(data)
        if cache is not None and config.set_timing_cache(cache, False):
            return cache
    except Exception:
        pass
    cache = config.create_timing_cache(b"")
    if cache is not None:
        config.set_timing_cache(cache, False)
    return cache


def _save_timing_cache(config, cache_path):
    cache = config.get_timing_cache()
    if cache is None:
        return
    serialized = cache.serialize()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".timing-", dir=cache_path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(memoryview(serialized))
        os.replace(tmp_path, cache_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _build_engine(onnx, engine, workspace_mib, context_profile, latent_shape, builder_optimization_level, precision, timing_cache_dir=None):
    if len(latent_shape) != 4 or type(latent_shape[0]) is not int or latent_shape[0] <= 0:
        raise ManifestError(f"Invalid latent_shape for TensorRT build: {latent_shape!r}")
    batch_size = latent_shape[0]
    trt = validate_precision(precision)

    class Logger(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)
            self.messages = []

        def log(self, severity, message):
            self.messages.append(f"{severity}: {message}")

    logger = Logger()
    builder = network = parser = config = profile = monitor = timing_cache = serialized = None
    cache_path = None
    try:
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(onnx)):
            errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise ManifestError(f"TensorRT {precision} ONNX parser failed:\n{errors}")
        config = builder.create_builder_config()
        config.builder_optimization_level = builder_optimization_level
        config.profiling_verbosity = trt.ProfilingVerbosity.NONE
        monitor = _make_progress_monitor(trt, comfy.utils.ProgressBar(100))
        config.progress_monitor = monitor
        # TensorRT 11 infers precision from the graph. Preserve default TF32 behavior.
        profile = builder.create_optimization_profile()
        profile.set_shape("context", *[(batch_size, context_profile[key], 2048) for key in ("min", "opt", "max")])
        if config.add_optimization_profile(profile) < 0:
            raise ManifestError("TensorRT rejected the context optimization profile.")
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib * 1024 * 1024)
        if timing_cache_dir is not None:
            cache_path = _timing_cache_path(timing_cache_dir, trt.__version__, workspace_mib, builder_optimization_level)
            timing_cache = _load_timing_cache(config, cache_path)
        serialized = builder.build_serialized_network(network, config)
        if monitor.cancelled:
            raise comfy.model_management.InterruptProcessingException()
        if serialized is None:
            raise ManifestError(f"TensorRT {precision} compilation failed:\n" + "\n".join(logger.messages[-30:]))
        if cache_path is not None:
            _save_timing_cache(config, cache_path)
        with engine.open("wb") as handle:
            handle.write(memoryview(serialized))
        return {
            "tensorrt_version": trt.__version__,
            "gpu_name": torch.cuda.get_device_name(),
            "compute_capability": list(torch.cuda.get_device_capability()),
        }
    finally:
        # Tracebacks retain locals on failure; release TensorRT owners before staging cleanup.
        parser = network = config = profile = monitor = timing_cache = builder = serialized = None


class ExportTensorRTPackage:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",), "clip": ("CLIP",), "vae": ("VAE",),
            "width": ("INT", {"default": 1024, "min": 64, "max": 16384, "step": 8}),
            "height": ("INT", {"default": 1536, "min": 64, "max": 16384, "step": 8}),
            "maximum_context_length": ("INT", {"default": 462, "min": 77, "max": 2048}),
            "optimization_context_length": ("INT", {"default": 308, "min": 77, "max": 2048}),
            "workspace_mib": ("INT", {"default": 1024, "min": 64, "max": 32768, "step": 64}),
            "builder_optimization_level": ("INT", {"default": 3, "min": 0, "max": 5}),
        }, "optional": {"precision": (list(PRECISIONS), {"default": "fp16"}),
                         "package_name": ("STRING", {"default": "", "tooltip": "Package folder; blank uses the checkpoint name. Use a separate folder for each LoRA chain."}),
                         "keep_intermediates_in_ram": ("BOOLEAN", {"default": False, "read_only": not ram_intermediates_available(), "tooltip": "Use RAM-backed /dev/shm for all build intermediates. Locked when shared memory is unavailable. Temporary contents are removed after success or failure."}),
                         "intermediate_directory": ("STRING", {"default": str(_PACKAGE_ROOT / "tmp"), "tooltip": "Temporary disk storage; ignored and locked in RAM mode. Relative paths use the ComfyUI directory. All build files are removed after success or failure."}),
                         "batch_size": ("INT", {"default": 1, "min": 1, "max": 64, "step": 1, "tooltip": "Fixed batch size compiled into the TensorRT engine (e.g., 1 for B1 or 2 for single-image CFG)."})},
            "hidden": {"dynprompt": "DYNPROMPT", "unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = ()
    FUNCTION = "convert"
    OUTPUT_NODE = True
    CATEGORY = "TensorRT/conversion"
    DESCRIPTION = "Builds a TensorRT 11 SDXL engine from native checkpoint and ordered LoRA loaders."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def convert(self, model, clip, vae, width, height, maximum_context_length, optimization_context_length,
                workspace_mib, builder_optimization_level, precision="fp16", dynprompt=None, unique_id=None, package_name="",
                keep_intermediates_in_ram=False, intermediate_directory="", batch_size=1):
        validate_precision(precision)
        if width <= 0 or height <= 0 or width % 8 or height % 8:
            raise ManifestError("Width and height must be positive multiples of 8.")
        if not _CONTEXT_MIN <= optimization_context_length <= maximum_context_length:
            raise ManifestError("Context lengths must satisfy 77 <= optimization <= maximum.")
        if not 0 <= builder_optimization_level <= 5 or workspace_mib <= 0:
            raise ManifestError("Builder optimization must be 0-5 and workspace must be positive.")
        if type(batch_size) is not int or batch_size <= 0:
            raise ManifestError("Batch size must be a positive integer.")
        chain = capture_dtypes(recover_chain(dynprompt, unique_id), model, clip, vae)
        root = _PACKAGE_ROOT.resolve()
        selected_name = package_name or default_package_name(chain)
        source_name(selected_name)
        package = (root / selected_name).resolve()
        if package.parent != root:
            raise ManifestError("Package path escapes the TensorRT model directory.")
        if keep_intermediates_in_ram:
            if not ram_intermediates_available():
                raise ManifestError("RAM intermediates are unavailable: /dev/shm must exist and be writable. Disable keep_intermediates_in_ram.")
            temporary_root = _RAM_ROOT
        else:
            temporary_root = Path(intermediate_directory).expanduser() if intermediate_directory else root / "tmp"
            if not temporary_root.is_absolute():
                temporary_root = Path(folder_paths.base_path) / temporary_root
            temporary_root = temporary_root.resolve()
            temporary_root.mkdir(parents=True, exist_ok=True)
        with package_lock(str(package) + ".build"):
            if (package / "manifest.json").exists() and read_manifest(package)["source"] != chain:
                raise ManifestError("Existing package belongs to a different model chain. Select a different package_name for this checkpoint/LoRA configuration.")
            with ExitStack() as stack:
                prefix = "comfy-tensorrt-" if keep_intermediates_in_ram else "build-"
                staging = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=prefix, dir=temporary_root)))
                root.mkdir(parents=True, exist_ok=True)
                publication = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".publish-", dir=root)))
                candidate = publication / engine_name(chain, width, height)
                exported = None
                try:
                    exported = materialize_unet(model, precision)
                    comfy.model_management.unload_all_models()
                    comfy.model_management.soft_empty_cache()
                    comfy.model_management.load_models_gpu([exported], force_patch_weights=True, force_full_load=True)
                    onnx = staging / "model.onnx"
                    onnx = _export_onnx(exported.model.diffusion_model, onnx, width, height, optimization_context_length, precision, batch_size)
                    comfy.model_management.unload_model_and_clones(exported)
                    exported = None
                    comfy.model_management.unload_all_models()
                    gc.collect()
                    comfy.model_management.soft_empty_cache()
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    profile = {"min": _CONTEXT_MIN, "opt": optimization_context_length, "max": maximum_context_length}
                    requirements = _build_engine(onnx, candidate, workspace_mib, profile,
                                                 (batch_size, 4, height // 8, width // 8), builder_optimization_level, precision,
                                                 root / ".timing_cache")
                    publish_engine(package, chain, candidate, (width, height), precision, requirements, publication)
                except BaseException as error:
                    # Failed tracing/build frames can retain the materialized UNet.
                    traceback.clear_frames(error.__traceback__)
                    if not isinstance(error, Exception):
                        raise
                    raise ManifestError(f"TensorRT {precision} export failed: {error}") from error
                finally:
                    try:
                        if exported is not None:
                            comfy.model_management.unload_model_and_clones(exported)
                    finally:
                        exported = None
                        gc.collect()
                        comfy.model_management.soft_empty_cache()
        return {"ui": {"text": [f"TensorRT package: {package}\nBuilt {precision} engine ({width}x{height}, batch_size={batch_size})."]}}


NODE_CLASS_MAPPINGS = {"ExportTensorRTPackage": ExportTensorRTPackage}
NODE_DISPLAY_NAME_MAPPINGS = {"ExportTensorRTPackage": "Export TensorRT Package (Fused Model)"}
