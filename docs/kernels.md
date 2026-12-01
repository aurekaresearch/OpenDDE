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

When [`opendde-kernel`](https://github.com/aurekaresearch/OpenDDE-Kernel) is
installed alongside OpenDDE on Linux `x86_64` with an NVIDIA GPU (Compute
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
