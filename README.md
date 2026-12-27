# immich-ml-vulkan

Thin overlay on top of official `ghcr.io/immich-app/immich-machine-learning` that enables hardware-accelerated Vulkan inference on AMD APUs (such as Vega 11 `gfx902`) and other Vulkan 1.2+ GPUs using the official `onnxruntime-ep-webgpu` (Dawn -> Vulkan/RADV) plugin execution provider.

## How it works

1. Installs `libvulkan1` and `mesa-vulkan-drivers` (RADV) onto the upstream Immich ML image and removes `libmimalloc` preload so Mesa/Dawn loads cleanly.
2. Installs `onnxruntime>=1.24.4` and `onnxruntime-ep-webgpu==0.6.0`.
3. Patches `immich_ml/sessions/ort.py` and `immich_ml/models/constants.py` to register `WebGpuExecutionProvider` via `ort.register_execution_provider_library` and attach it through `SessionOptions.add_provider_for_devices`, with automatic CPU fallback when no Vulkan adapter is present.
4. CI verifies the built container end-to-end on Mesa Lavapipe via `smoke_test.py` before pushing to GHCR.

## Optional environment variables

- `IMMICH_WEBGPU_FP16=0`: disable automatic FP16 model derivation on WebGPU (defaults to `1`, matching upstream GPU providers).
- `IMMICH_WEBGPU_ADAPTER_INDEX=0`: pin Dawn to a specific Vulkan adapter index when multiple GPUs exist.
