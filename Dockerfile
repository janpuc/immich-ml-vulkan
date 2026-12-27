FROM ghcr.io/immich-app/immich-machine-learning:v3.3.5@sha256:5b28c9352c8374b8a1ed96fbdd8d6755fea6e43510ec43fdf6538aa02ea40f56

USER root

# Match upstream openvino/rocm images by disabling mimalloc preload before Mesa/Vulkan ICD loads.
RUN rm -f /etc/ld.so.preload && \
    apt-get update && \
    apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers vulkan-tools && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Upgrade onnxruntime to >=1.24.4 if needed and install the official WebGPU (Dawn/Vulkan) plugin EP.
RUN if command -v uv >/dev/null 2>&1; then \
        uv pip install --python /opt/venv/bin/python --no-cache "onnxruntime>=1.24.4,<2" "onnxruntime-ep-webgpu==0.6.0"; \
    elif /opt/venv/bin/python -m pip --version >/dev/null 2>&1; then \
        /opt/venv/bin/python -m pip install --no-cache-dir "onnxruntime>=1.24.4,<2" "onnxruntime-ep-webgpu==0.6.0"; \
    else \
        /opt/venv/bin/python -m ensurepip --upgrade && \
        /opt/venv/bin/python -m pip install --no-cache-dir "onnxruntime>=1.24.4,<2" "onnxruntime-ep-webgpu==0.6.0"; \
    fi

COPY patch_immich_webgpu.py /tmp/patch_immich_webgpu.py
RUN /opt/venv/bin/python /tmp/patch_immich_webgpu.py && rm -f /tmp/patch_immich_webgpu.py

# Verify module imports cleanly at build time.
RUN /opt/venv/bin/python -c "import onnxruntime as ort, onnxruntime_ep_webgpu as ep, immich_ml.sessions.ort; print('ORT', ort.__version__, 'WebGPU EP:', ep.get_ep_name(), ep.get_library_path())"
