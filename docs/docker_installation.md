# Docker Installation

> Inference does not download a model checkpoint. Install it under
> `$OPENDDE_ROOT_DIR/checkpoint/` or pass it with `--load_checkpoint_path`. See
> [checkpoints.md](./checkpoints.md).

The official `aurekaresearch/opendde:v2` image includes Ubuntu 24.04, CUDA 13.0,
Python 3.13, PyTorch 2.12, `OpenDDE` 2.0.0 (`opendde` CLI), and **`OpenDDE-Kernel`
GPU acceleration pre-installed** (automatically activated for `opendde_v2` on
NVIDIA GPUs with Compute Capability ≥ 8.0). For runtime data, prediction flags,
and preprocessing, see [inference_instructions.md](./inference_instructions.md).

## 1. Verify Docker GPU support

Install Docker and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html),
then pull the image and verify GPU and kernel readiness:

```bash
docker pull aurekaresearch/opendde:v2
docker run --rm --gpus all aurekaresearch/opendde:v2 opendde doctor
docker run --rm --gpus all aurekaresearch/opendde:v2 opendde-kernel-doctor
```

## 2. Optional: Build the image locally

To rebuild the image from this repository (all dependencies, including
`opendde-kernel`, are installed from PyPI):

```bash
docker build -t aurekaresearch/opendde:v2 .
```

## 3. Prepare runtime data

OpenDDE reads the checkpoint and the common/search runtime data from
`OPENDDE_ROOT_DIR` (defaults to `/opendde_data` inside the container):

```bash
export OPENDDE_ROOT_DIR="$PWD/opendde_data"
```

Download the checkpoint and runtime files with Docker (mounting this checkout
at `/workspace`):

```bash
docker run --rm \
  -v "$OPENDDE_ROOT_DIR":/opendde_data \
  -v "$PWD":/workspace -w /workspace \
  aurekaresearch/opendde:v2 \
  bash scripts/download_opendde_data.sh \
    --root /opendde_data
```

For runs that disable MSA/template/RNA-MSA preprocessing, skip the search
databases:

```bash
docker run --rm \
  -v "$OPENDDE_ROOT_DIR":/opendde_data \
  -v "$PWD":/workspace -w /workspace \
  aurekaresearch/opendde:v2 \
  bash scripts/download_opendde_data.sh \
    --root /opendde_data \
    --skip-search-database
```

## 4. Run inference

The command below assumes `tiny.json` exists in the current host directory (see
[../README.md](../README.md) for the minimal input example):

```bash
mkdir -p output

docker run --rm --gpus all --shm-size=4g \
  -v "$OPENDDE_ROOT_DIR":/opendde_data:ro \
  -v "$PWD":/workspace -w /workspace \
  -v "$PWD/output":/output \
  aurekaresearch/opendde:v2 \
  opendde pred \
    -i /workspace/tiny.json \
    -o /output \
    -n opendde_v2 \
    --dtype bf16 \
    --use_msa false \
    --use_template false \
    --use_rna_msa false \
    --sample 1 \
    --step 25 \
    --cycle 10
```

Set `-e OPENDDE_KERNEL=0` to disable `OpenDDE-Kernel` acceleration and run
standard PyTorch/cuEquivariance inference. For production inference options,
MSA/template preprocessing, and checkpoint configuration, see
[inference_instructions.md](./inference_instructions.md).
