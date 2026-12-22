# STRODOX cloud GPU worker: Blender 5.3.1 Cycles OptiX + headless EEVEE (EGL), audit 2026-12-16.
# Targets: Salad lowest-priority RTX 4090 / RTX 5090 and Vast.ai Interruptible RTX 5090 (RunPod Spot retired).
# Host requirement: NVIDIA driver >= R570 (CUDA 12.8+) for RTX 5090 Blackwell; worker.sh rejects older offers.
#
# Build (the checksum is mandatory and comes from the official
# https://download.blender.org/release/Blender5.3/blender-5.3.1.sha256 file, never from this repo):
#   docker build --build-arg BLENDER_SHA256=<sha256 of blender-5.3.1-linux-x64.tar.xz> \
#     -t strodox/cloud-worker:5.3.1 scripts/cinema/cloud
# Run: JOB_REMOTE + R2_* credentials (+ provider env) at runtime; ENTRYPOINT is tini -> worker.sh.
#      The CPU encode worker uses the same image: --entrypoint /opt/strodox/cloud/encode_worker.sh
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG BLENDER_MAJOR=5.3
ARG BLENDER_VERSION=5.3.1
ARG BLENDER_SHA256
ARG BLENDER_URL=https://download.blender.org/release/Blender${BLENDER_MAJOR}/blender-${BLENDER_VERSION}-linux-x64.tar.xz

# graphics = EGL/Vulkan user-space driver libs mounted by the NVIDIA container toolkit (headless EEVEE gate).
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    EGL_PLATFORM=surfaceless \
    __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json \
    VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json \
    VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
    BLENDER_THREADS=4 \
    CONCURRENCY=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl xz-utils ffmpeg rclone jq tini procps python3 python3-pip \
      libglvnd0 libegl1 libgl1 libgles2 libopengl0 libvulkan1 \
      libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libfontconfig1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# vastai: instance self-destroy for the kill-switch; awscli: legacy one-shot render_cloud.sh sync.
RUN pip3 install --no-cache-dir --break-system-packages vastai awscli

RUN test -n "${BLENDER_SHA256}" || { echo "ERROR: --build-arg BLENDER_SHA256 is required" >&2; exit 1; } \
    && curl -fSL "${BLENDER_URL}" -o /tmp/blender.tar.xz \
    && echo "${BLENDER_SHA256}  /tmp/blender.tar.xz" | sha256sum -c - \
    && mkdir -p /opt/blender \
    && tar -xf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 \
    && rm -f /tmp/blender.tar.xz \
    && ln -s /opt/blender/blender /usr/local/bin/blender \
    && blender --version | grep -q "Blender ${BLENDER_VERSION}"

# Explicit NVIDIA ICD manifests: the toolkit mounts the libraries but not always these JSON files; without them
# glvnd/Vulkan fall back to Mesa llvmpipe/lavapipe (eevee_cloud_gate.py aborts on that).
RUN mkdir -p /usr/share/glvnd/egl_vendor.d /etc/vulkan/icd.d \
    && printf '{\n  "file_format_version": "1.0.0",\n  "ICD": { "library_path": "libEGL_nvidia.so.0" }\n}\n' \
       > /usr/share/glvnd/egl_vendor.d/10_nvidia.json \
    && printf '{\n  "file_format_version": "1.0.1",\n  "ICD": { "library_path": "libGLX_nvidia.so.0", "api_version": "1.4.303" }\n}\n' \
       > /etc/vulkan/icd.d/nvidia_icd.json

WORKDIR /work
COPY render_cloud.sh /usr/local/bin/render_cloud.sh
COPY worker.sh encode_worker.sh render_worker.py cycles_zero_compromise.py eevee_cloud_gate.py \
     encode_prep.py exr_to_display.py /opt/strodox/cloud/
RUN chmod +x /usr/local/bin/render_cloud.sh /opt/strodox/cloud/worker.sh /opt/strodox/cloud/encode_worker.sh

ENTRYPOINT ["/usr/bin/tini", "-g", "--", "/opt/strodox/cloud/worker.sh"]
