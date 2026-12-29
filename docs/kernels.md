# Kernel Configuration


OpenDDE has a safe PyTorch path and optional GPU kernels.

## LayerNorm

Default:

```bash
export LAYERNORM_TYPE=torch
```

Optional CUDA LayerNorm:

```bash
export LAYERNORM_TYPE=fast_layernorm
```

Use `torch` for CPU, debugging, or environments where CUDA extension compilation
is unavailable.

## Triangle kernels

Both triangle attention and triangle multiplication support:

| Value | Meaning |
| --- | --- |
| `auto` | Use cuEquivariance when available, otherwise PyTorch. |
| `cuequivariance` | Force cuEquivariance GPU kernels. |
| `torch` | Select OpenDDE's PyTorch triangle implementation. Distributed CUDA BF16 triangle attention also uses Triton for attention-bias fusion. |

CLI flags:

```bash
python runner/batch_inference.py pred \
  --triatt_kernel auto \
  --trimul_kernel auto
```

## OpenDDE-Kernel (optional)

On Linux x86_64 and ARM64 (`aarch64`), `opendde[gpu]` installs
`opendde-kernel>=1.1.1,<2`. The prebuilt wheels require glibc 2.34 or newer on
x86_64 and 2.38 or newer on ARM64. See the [Kernel installation guide](https://github.com/aurekaresearch/OpenDDE-Kernel/blob/main/docs/INSTALLATION.md)
for CUDA and system library requirements.

Kernel 1.1.1 supports compatible OpenDDE 2.x releases, including 2.0.1.
Upgrade from Kernel 1.1.0 before using the separate `opendde-kernel` command
with mixed inputs, `--portable`, or `--cp-low-memory` on OpenDDE 2.0.1.
The cuEquivariance backend remains specific to Linux x86_64. On Linux ARM64,
OpenDDE keeps Kernel acceleration enabled and uses PyTorch for fallback
operations. Multi-GPU inference defaults to the `baseline` context-parallel
profile because the portable profiles require cuEquivariance.

When [`opendde-kernel`](https://github.com/aurekaresearch/OpenDDE-Kernel) is
installed alongside OpenDDE on Linux `x86_64` or `aarch64` with an NVIDIA GPU (Compute
Capability ≥ 8.0), standard `opendde_v2` inference commands (`opendde pred`,
`python runner/batch_inference.py pred`, and `python runner/inference.py`)
**automatically** activate it through
`opendde_kernel.opendde_inference_context(configs)` before job scheduling and
model construction:

```bash
opendde pred -i examples/cofold/input.json -o ./output -n opendde_v2 --dtype bf16
```

- **Environment controls**:
  - `OPENDDE_KERNEL=auto` (default): automatically activate on supported CUDA GPUs for `opendde_v2`; fall back cleanly when `opendde-kernel` is absent or on CPU/MPS/non-v2 models.
  - `OPENDDE_KERNEL=0`: disable OpenDDE-Kernel and run standard OpenDDE inference.
  - `OPENDDE_KERNEL=1`: require OpenDDE-Kernel and fail fast if it is unavailable or incompatible.
  - `OPENDDE_KERNEL_MEMORY_MODE=low_memory`: enable row-owned low-memory mode for long sequences under multi-GPU context parallelism (`torchrun --standalone --nproc-per-node=4 -m runner.batch_inference pred ...`).
  - `OPENDDE_KERNEL_NUMERIC_MODE=compat`: closer arithmetic parity with reference PyTorch in context-parallel mode.
- **Note**: `opendde-kernel` acceleration targets `opendde_v2` checkpoints (`opendde_v1` automatically uses the standard OpenDDE path).
- **Custom programmatic routing**: advanced callers can still invoke `opendde_kernel.enable(...)` / `opendde_kernel.disable()` directly before constructing `InferenceRunner`.

## Compatibility run

```bash
LAYERNORM_TYPE=torch python runner/batch_inference.py pred \
  -i examples/cofold/input.json \
  -o ./output \
  -n opendde_v2 \
  --use_msa false \
  --use_template false \
  --use_rna_msa false \
  --triatt_kernel torch \
  --trimul_kernel torch \
  --sample 1 \
  --step 200 \
  --cycle 10 \
  --dtype fp32
```
