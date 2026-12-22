# STRODOX Cloud GPU Worker: Blender 5.3.1 Cycles OptiX + OIDN 2.5 GPU (Ubuntu 24.04 / CUDA 12.8.2)
# Default target: SaladCloud Lowest (Batch) RTX 4090 (24 GB, $0.160/hr), host driver >= 570.26.
#
# Build (BLENDER_SHA256 is mandatory and must match the official Blender 5.3.1 release checksum):
#   docker build --build-arg BLENDER_SHA256=<sha256-of-blender-5.3.1-linux-x64.tar.xz> \
#     -t strodox/cloud-worker:5.3.1 scripts/cinema/cloud/docker
FROM nvidia/cuda:12.8.2-base-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG BLENDER_MAJOR=5.3
ARG BLENDER_VERSION=5.3.1
ARG BLENDER_SHA256
ARG BLENDER_URL=https://download.blender.org/release/Blender${BLENDER_MAJOR}/blender-${BLENDER_VERSION}-linux-x64.tar.xz

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    CONCURRENCY=1 \
    BLENDER_THREADS=4 \
    LEASE_TTL=900 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl xz-utils tini procps python3 python3-pip \
      libglvnd0 libegl1 libgl1 libgles2 libopengl0 \
      libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libsm6 libfontconfig1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --break-system-packages boto3

RUN test -n "${BLENDER_SHA256}" || { echo "ERROR: --build-arg BLENDER_SHA256 is required" >&2; exit 1; } \
    && curl -fSL "${BLENDER_URL}" -o /tmp/blender.tar.xz \
    && echo "${BLENDER_SHA256}  /tmp/blender.tar.xz" | sha256sum -c - \
    && mkdir -p /opt/blender \
    && tar -xf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 \
    && rm -f /tmp/blender.tar.xz \
    && ln -s /opt/blender/blender /usr/local/bin/blender \
    && blender --version | grep -q "Blender ${BLENDER_VERSION}" \
    && /opt/blender/${BLENDER_MAJOR}/python/bin/python3* -m pip install --no-cache-dir boto3

WORKDIR /work
COPY worker.py /opt/strodox/cloud/worker.py
RUN chmod +x /opt/strodox/cloud/worker.py

ENTRYPOINT ["/usr/bin/tini", "-g", "--", "python3", "/opt/strodox/cloud/worker.py"]
