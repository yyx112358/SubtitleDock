# Base image includes the CUDA 12 runtime, cuBLAS and cuDNN 9. CTranslate2
# 4.9.3 wheels link against cuBLAS 12 and cuDNN 9 (not cuDNN 8).
ARG BASE_IMAGE=nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04
FROM ${BASE_IMAGE}

ARG APT_MIRROR=
ARG PIP_INDEX_URL=https://pypi.org/simple

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_INDEX_URL=${PIP_INDEX_URL} \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

# Ubuntu 24.04 ships Python 3.12; the pinned web stack requires Python >= 3.11.
RUN set -eux; \
    if [ -n "${APT_MIRROR}" ]; then \
      for file in /etc/apt/sources.list /etc/apt/sources.list.d/ubuntu.sources; do \
        if [ -f "$file" ]; then \
          sed -i -E \
            -e "s#https?://(archive|security)\\.ubuntu\\.com/ubuntu/#http://${APT_MIRROR}/ubuntu/#g" \
            -e "s#https?://ports\\.ubuntu\\.com/ubuntu-ports/#http://${APT_MIRROR}/ubuntu/#g" \
            "$file"; \
        fi; \
      done; \
    fi; \
    # CUDA is already present in the base image; drop NVIDIA's apt source so
    # apt-get update does not depend on developer.nvidia.com being reachable.
    rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/nvidia*.list; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
      ca-certificates ffmpeg python3 python3-venv libgomp1; \
    rm -rf /var/lib/apt/lists/*

# Separate layer for SMB/CIFS support; keeps the heavy FFmpeg apt layer cached.
RUN apt-get update \
    && apt-get install -y --no-install-recommends cifs-utils \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY subtitledock /app/subtitledock

ENV DATA_DIR=/data \
    INBOX_DIR=/inbox \
    MODEL_DIR=/models

RUN mkdir -p /data /inbox /models
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)" || exit 1

CMD ["python", "-m", "subtitledock.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
