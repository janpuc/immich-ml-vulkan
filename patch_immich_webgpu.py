"""Patches Immich ML v3.3.5 to register and prefer ONNX Runtime WebGpuExecutionProvider (Vulkan/Dawn)."""

from pathlib import Path

CONSTANTS_PATH = Path("/usr/src/immich_ml/models/constants.py")
ORT_PATH = Path("/usr/src/immich_ml/sessions/ort.py")


def patch_constants() -> None:
    src = CONSTANTS_PATH.read_text()
    target = 'SUPPORTED_PROVIDERS = [\n    "nv_tensorrt_rtx",'
    replacement = 'SUPPORTED_PROVIDERS = [\n    "WebGpuExecutionProvider",\n    "nv_tensorrt_rtx",'
    assert target in src, f"Expected SUPPORTED_PROVIDERS anchor not found in {CONSTANTS_PATH}"
    CONSTANTS_PATH.write_text(src.replace(target, replacement, 1))


def patch_ort() -> None:
    src = ORT_PATH.read_text()

    # 1. Register onnxruntime_ep_webgpu right after nv_tensorrt_rtx registration.
    reg_target = '''    except Fail as e:
        log.info(f"TensorRT-RTX is unavailable: {e}")'''
    reg_replacement = '''    except Fail as e:
        log.info(f"TensorRT-RTX is unavailable: {e}")

try:
    import onnxruntime_ep_webgpu as _webgpu_ep
except ImportError:
    _webgpu_ep = None
else:
    try:
        ort.register_execution_provider_library(_webgpu_ep.get_ep_name(), _webgpu_ep.get_library_path())
    except Exception as e:
        log.info(f"WebGPU EP is unavailable: {e}")


def _webgpu_ep_device() -> Any | None:
    if _webgpu_ep is None:
        return None
    try:
        ep_name = _webgpu_ep.get_ep_name()
        return next((d for d in ort.get_ep_devices() if d.ep_name == ep_name), None)
    except Exception as e:
        log.info(f"WebGPU EP device probe failed: {e}")
        return None'''
    assert reg_target in src, "Expected nv_tensorrt_rtx registration anchor not found in ort.py"
    src = src.replace(reg_target, reg_replacement, 1)

    # 2. Allow opting out of FP16 on WebGPU via IMMICH_WEBGPU_FP16=0.
    half_target = '''    @cached_property
    def half(self) -> bool:
        return not (settings.legacy_models or self.provider == "CPUExecutionProvider")'''
    half_replacement = '''    @cached_property
    def half(self) -> bool:
        import os
        if self.provider == "WebGpuExecutionProvider" and os.environ.get("IMMICH_WEBGPU_FP16", "1") == "0":
            return False
        return not (settings.legacy_models or self.provider == "CPUExecutionProvider")'''
    assert half_target in src, "Expected GraphSpec.half anchor not found in ort.py"
    src = src.replace(half_target, half_replacement, 1)

    # 3. Attach WebGpuExecutionProvider via plugin EP device API (with CPU fallback) when selected.
    sess_target = '''    def session(self, graph: Path, sess_options: ort.SessionOptions | None = None) -> ort.InferenceSession:
        return ort.InferenceSession(
            graph.as_posix(),
            providers=self.providers,
            provider_options=self.provider_options,
            sess_options=sess_options or self.sess_options(),
            disabled_optimizers=self.disabled_optimizers,
        )'''
    sess_replacement = '''    def session(self, graph: Path, sess_options: ort.SessionOptions | None = None) -> ort.InferenceSession:
        opts = sess_options or self.sess_options()
        if self.provider == "WebGpuExecutionProvider":
            dev = _webgpu_ep_device()
            if dev is not None:
                import os
                wg_opts: dict[str, str] = {}
                adapter_idx = os.environ.get("IMMICH_WEBGPU_ADAPTER_INDEX", "").strip()
                if adapter_idx:
                    wg_opts["adapterIndex"] = adapter_idx
                opts.add_provider_for_devices([dev], wg_opts)
                return ort.InferenceSession(
                    graph.as_posix(),
                    sess_options=opts,
                    disabled_optimizers=self.disabled_optimizers,
                )
        return ort.InferenceSession(
            graph.as_posix(),
            providers=self.providers,
            provider_options=self.provider_options,
            sess_options=opts,
            disabled_optimizers=self.disabled_optimizers,
        )'''
    assert sess_target in src, "Expected GraphSpec.session anchor not found in ort.py"
    src = src.replace(sess_target, sess_replacement, 1)

    # 4. Discover WebGpuExecutionProvider in _providers_default() via get_ep_devices().
    prov_target = '''    available_providers = set(ort.get_available_providers())
    log.debug(f"Available ORT providers: {available_providers}")'''
    prov_replacement = '''    available_providers = set(ort.get_available_providers())
    if _webgpu_ep_device() is not None:
        available_providers.add("WebGpuExecutionProvider")
    log.debug(f"Available ORT providers: {available_providers}")'''
    assert prov_target in src, "Expected _providers_default anchor not found in ort.py"
    src = src.replace(prov_target, prov_replacement, 1)

    ORT_PATH.write_text(src)


if __name__ == "__main__":
    patch_constants()
    patch_ort()
    print("Patched Immich ML for ONNX Runtime WebGpuExecutionProvider successfully.")
