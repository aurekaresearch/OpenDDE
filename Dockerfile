# syntax=docker/dockerfile:1
# Release-optimized OpenDDE v2 GPU image:
# - Slim nvidia/cuda:13.0.1-base-ubuntu24.04 base (~250 MB vs ~9 GB devel)
# - Python 3.13 + PyTorch 2.12 (CUDA 13.0) + cuEquivariance + OpenDDE-Kernel from PyPI
# - Self-contained `opendde` CLI + `runner` package ready to run out of the box
#
# Build from the repository root:
#   docker build -t opendde:v2-py313 .

FROM nvidia/cuda:13.0.1-base-ubuntu24.04

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_SYSTEM_PYTHON=1 \
    UV_BREAK_SYSTEM_PACKAGES=1 \
    UV_NO_CACHE=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PYTHON_BIN_DIR=/usr/local/bin \
    OPENDDE_ROOT_DIR=/opendde_data \
    OPEN_DDE_KERNEL_CACHE_DIR=/root/.cache/opendde-kernel \
    LAYERNORM_TYPE=torch

ARG APT_MIRROR=""

# Minimal runtime system dependencies:
# - gcc + libc6-dev: required at runtime by Triton's lightweight CUDA stub compiler
# - hmmer + kalign + zstd: local template/RNA-MSA preprocessing and database unpacking
# - libglib2.0-0, libgl1, libxrender1: RDKit runtime shared libs
# - libibverbs1, librdmacm1, ibverbs-providers: multi-GPU NCCL/RDMA transport
RUN if [ -n "$APT_MIRROR" ]; then \
        sed -i "s|http://archive.ubuntu.com/ubuntu|${APT_MIRROR}|g; s|http://security.ubuntu.com/ubuntu|${APT_MIRROR}|g" /etc/apt/sources.list.d/ubuntu.sources; \
    fi && \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        gcc \
        hmmer \
        ibverbs-providers \
        kalign \
        libc6-dev \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libibverbs1 \
        librdmacm1 \
        libxrender1 \
        tzdata \
        zstd \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/* /tmp/* /var/tmp/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

RUN uv python install 3.13 --default && \
    ln -s "$(python -c 'import sys; print(sys.prefix)')" /opt/python/current && \
    python --version

ENV PATH="/opt/python/current/bin:${PATH}"

WORKDIR /app

COPY pyproject.toml LICENSE LICENSE-OpenDDE-v2.md MANIFEST.in README.md CHANGELOG.md ./
COPY opendde/ opendde/
COPY runner/ runner/
COPY scripts/ scripts/

# Install OpenDDE + GPU stack (PyTorch 2.12 CUDA 13.0, OpenDDE-Kernel, cuEquivariance)
# and strip build/cache/source duplicates in the same layer to keep the image compact.
RUN uv pip install ".[gpu]" && \
    rm -rf /app/opendde /app/runner /app/pyproject.toml /app/MANIFEST.in \
           /root/.cache /tmp/* /var/tmp/* build *.egg-info && \
    find /opt/python/current/lib -type d -name "__pycache__" -prune -exec rm -rf {} + && \
    python -c "import torch, opendde, opendde_kernel; print('OpenDDE', opendde.__version__, 'Python', __import__('sys').version.split()[0], 'PyTorch', torch.__version__, 'CUDA', torch.version.cuda, 'OpenDDE-Kernel', opendde_kernel.__version__)" && \
    opendde --version && \
    opendde --help >/dev/null

WORKDIR /workspace
VOLUME ["/opendde_data"]
