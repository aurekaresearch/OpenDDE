# OpenDDE

![OpenDDE-v2 Benchmarks](assets/opendde_v2_benchmarks.png)
<p align="center"><em>OpenDDE-v2 structure prediction.</em></p>

![Version](https://img.shields.io/badge/version-2.0.1-blue)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue)
![Code License](https://img.shields.io/badge/code%20%26%20v1-Apache--2.0-green)
![v2 Weights License](https://img.shields.io/badge/v2%20weights-OpenDDE--v2%20Community%20License-blueviolet)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-OpenDDE-yellow)](https://huggingface.co/aurekaresearch/OpenDDE)
[![Slack](https://img.shields.io/badge/Slack-Join%20Community-4A154B)](https://join.slack.com/t/opendde/shared_invite/zt-4ivezia4h-RKMaBPm~c92C__YOztPKHA)

OpenDDE is an open-source, all-atom biomolecular foundation model that turns co-folding into a scalable engine for structure prediction, constraint-conditioned modeling, and _de novo_ binder design in drug discovery.

![De Novo Antibody Design Across 9 Targets](assets/opendde_antibody_9targets.png)
<p align="center"><em>De novo antibody design across nine therapeutic targets.</em></p>

![Epitope-Constrained Co-Folding](assets/opendde_constraint_ranked_tiers.png)
<p align="center"><em>Epitope-constrained antibody–antigen co-folding.</em></p>

## News

- **Join the OpenDDE community on [Slack](https://join.slack.com/t/opendde/shared_invite/zt-4ivezia4h-RKMaBPm~c92C__YOztPKHA).**
- **2026-12-01: We release OpenDDE 2.0.0 (`opendde_v2`)! Read the [technical report](assets/OpenDDE_v2.pdf).**
    - 1B-parameter model for all-atom structure prediction, constraint-conditioned co-folding, and _de novo_ binder design.
    - Includes optional `OpenDDE-Kernel` acceleration ([docs/kernels.md](docs/kernels.md)) and a minimal finetuning entry point ([runner/finetune.py](runner/finetune.py)).
    - Model weights on Hugging Face: [**opendde_v2_co.pt**](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v2/opendde_v2_co.pt) (**recommended, cofold & design**) | [opendde_v2.pt](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v2/opendde_v2.pt) (cofold only).
    - Official v2 Docker image with built-in `OpenDDE-Kernel` GPU acceleration: `docker pull aurekaresearch/opendde:v2`.
    - License: [OpenDDE-v2 Community License](LICENSE-OpenDDE-v2.md).

- **2026-10-09: We release OpenDDE v1.2.0 with constraint-guided (conditional) inference! Read the [technical report](assets/OpenDDE_Conditional_Inference.pdf).**
    - Steer the sampler with partial knowledge of an antibody–antigen interface (contacts, movable chains, epitope) via `--use_tfg_guidance true`, without changing the weights. See [docs/tfg_constraint_guidance.md](docs/tfg_constraint_guidance.md).

- **2026-07-03: We release OpenDDE-preview (co-folding)! Read the [technical report](https://arxiv.org/abs/2607.03787) and visit the [website](https://aurekaresearch.github.io/OpenDDE-Website).**
    - Model weights can be downloaded from Hugging Face: [opendde.pt](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v1/opendde.pt) | [opendde_abag.pt](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v1/opendde_abag.pt).
    - The v1 Docker image can be pulled with `docker pull aurekaresearch/opendde:v1`.
    - The [2026ARK-AB Benchmark](benchmarks/2026ARK_AB) is now available.

## Installation

OpenDDE 2.0.1 supports CPython 3.12–3.14. On Linux x86_64 and ARM64 (`aarch64`), upgrade from PyPI to install [OpenDDE-Kernel](docs/kernels.md#opendde-kernel-optional) with PyTorch 2.12.1 and CUDA 13.0.

```bash
python -m pip install --upgrade "opendde[gpu]==2.0.1"
```

### Use Docker

The official `aurekaresearch/opendde:v2` image ships Python `3.13`, PyTorch `2.12` (CUDA `13.0`), `OpenDDE` 2.0.0, and **`OpenDDE-Kernel` GPU acceleration pre-installed** (automatically activated for `opendde_v2` on supported NVIDIA GPUs):

```bash
docker pull aurekaresearch/opendde:v2
docker run --rm --gpus all aurekaresearch/opendde:v2 opendde doctor
```

To rebuild the image locally from this repository:

```bash
docker build -t aurekaresearch/opendde:v2 .
```

See [docs/docker_installation.md](docs/docker_installation.md) for GPU checks and data mounts, and [docs/kernels.md](docs/kernels.md#opendde-kernel-optional) for `OpenDDE-Kernel` runtime switches (`OPENDDE_KERNEL=auto|0|1`).

### Install from source

```bash
git clone https://github.com/aurekaresearch/OpenDDE.git
cd OpenDDE
uv venv --python 3.13
```

CPU:

```bash
uv pip install --python .venv --torch-backend cpu -e .
```

NVIDIA GPU (Linux `x86_64` or `aarch64`, installs `opendde-kernel` and PyTorch CUDA 13.0 directly from PyPI):

```bash
uv pip install --python .venv -e ".[gpu]"
```

For runtime-data setup and additional installation details, see [docs/inference_instructions.md](docs/inference_instructions.md).

## Model and Runtime Data

OpenDDE reads checkpoints and runtime assets from `OPENDDE_ROOT_DIR`, defaulting to `~/.cache/opendde` when unset:

```text
$OPENDDE_ROOT_DIR/
├── checkpoint/opendde_v2.pt
├── common/
└── search_database/        # needed for local template/RNA-MSA preprocessing
```

Prepare the runtime layout from a source checkout:

```bash
export OPENDDE_ROOT_DIR=/path/to/opendde_data
bash scripts/download_opendde_data.sh
```

For runs that disable protein MSA, template search, and RNA MSA, search databases are not needed:

```bash
bash scripts/download_opendde_data.sh --skip-search-database
```

Released checkpoints:

| Checkpoint         | Model                      | License                                               | Use case                                                                                       | Download                                                                                                                                           |
| ------------------ | -------------------------- | ----------------------------------------------------- | ---------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `opendde_v2_co.pt` | `opendde_v2` (recommended) | [OpenDDE-v2 Community License](LICENSE-OpenDDE-v2.md) | 1B-parameter v2 checkpoint for co-folding and _de novo_ biologics design.                      | [opendde_v2_co.pt](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v2/opendde_v2_co.pt) |
| `opendde_v2.pt`    | `opendde_v2`               | [OpenDDE-v2 Community License](LICENSE-OpenDDE-v2.md) | 1B-parameter general-purpose checkpoint with co-folding and constraint-conditioned prediction. | [opendde_v2.pt](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v2/opendde_v2.pt)       |
| `opendde.pt`       | `opendde_v1`               | [Apache-2.0](LICENSE)                                 | General-purpose v1 checkpoint.                                                                 | [opendde.pt](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v1/opendde.pt)             |
| `opendde_abag.pt`  | `opendde_v1`               | [Apache-2.0](LICENSE)                                 | v1 checkpoint tuned on antibody–antigen complexes.                                             | [opendde_abag.pt](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v1/opendde_abag.pt)   |

Inference loads `$OPENDDE_ROOT_DIR/checkpoint/opendde_v2.pt` by default for `-n opendde_v2` (and `opendde.pt` for `-n opendde_v1`), or an explicit path via `--load_checkpoint_path` (e.g. `-n opendde_v2 --load_checkpoint_path "$OPENDDE_ROOT_DIR/checkpoint/opendde_v2_co.pt"` for design). See [docs/checkpoints.md](docs/checkpoints.md) and [docs/supported_models.md](docs/supported_models.md) for details.

## Running Your First Prediction

Save this minimal input as `tiny.json`:

```json
[
    {
        "name": "tiny",
        "modelSeeds": [101],
        "sequences": [
            {
                "proteinChain": {
                    "sequence": "ACDEFGHIK",
                    "count": 1
                }
            }
        ]
    }
]
```

Run a prediction with external searches disabled:

```bash
docker run --rm \
  -v "$PWD":/workspace -w /workspace \
  -v /path/to/opendde_data:/opendde_data \
  --gpus all \
  aurekaresearch/opendde:v2 opendde pred \
  -i tiny.json \
  -o ./output \
  -n opendde_v2 \
  --dtype bf16 \
  --use_msa false \
  --use_template false \
  --use_rna_msa false \
  --sample 1 \
  --step 25 \
  --cycle 10
```

> [!TIP]
> **Diffusion steps (`--step`)**: Setting `--step 25` is usually sufficient for strong accuracy and much faster inference. Use `--step 200` (the CLI default) for more stable predictions on challenging targets.

Inference defaults to `bf16` (pass `--dtype fp32` for full precision), automatically uses `OpenDDE-Kernel` on supported NVIDIA GPUs when installed (set `OPENDDE_KERNEL=0` to disable), and reads seeds from `modelSeeds` unless `--seeds` is passed. Outputs are written under `output/<job_name>/seed_<seed>/predictions/`.

For production runs, enable `--use_msa true`, `--use_template true`, or `--use_rna_msa true` as needed. Inputs are top-level JSON lists of jobs supporting `proteinChain`, `dnaSequence`, `rnaSequence`, `ligand`, `ion`, and optional `covalent_bonds` (see [docs/infer_json_format.md](docs/infer_json_format.md) for the full schema).

## Constraints

OpenDDE supports two independent constraint mechanisms per job:

| Mechanism                                        | JSON key              | Supported models                                 | CLI flag                  | Kinds                                  |
| ------------------------------------------------ | --------------------- | ------------------------------------------------ | ------------------------- | -------------------------------------- |
| `constraint_embedder` (trunk conditioning)       | `distance_constraint` | `opendde_v2` only (`opendde_v1` raises an error) | None                      | `site`, `pair`                         |
| Training-Free Guidance (TFG, diffusion steering) | `constraint`          | `opendde_v2` and `opendde_v1`                    | `--use_tfg_guidance true` | `contact`, `movable_chains`, `epitope` |

Run the bundled `distance_constraint` examples (`opendde_v2`):

```bash
python runner/batch_inference.py pred \
  -i examples/constraint/example_constraint_msa.json \
  -o ./output \
  -n opendde_v2 \
  --use_msa true
```

Run TFG constraint guidance (works with `-n opendde_v2` or `-n opendde_v1`):

```bash
python runner/batch_inference.py pred \
  -i examples/tfg/1a14/1a14_contact.json \
  -o ./output \
  -n opendde_v2 \
  --use_tfg_guidance true
```

See [docs/constraints.md](docs/constraints.md) for runnable JSON cases of both mechanisms, [docs/tfg_constraint_guidance.md](docs/tfg_constraint_guidance.md) for TFG settings, and [examples/tfg/README.md](examples/tfg/README.md) for antibody–antigen TFG walkthroughs.

## Design

OpenDDE generates backbones at masked polymer positions directly through `runner/batch_inference.py pred`:

- Use the design-optimized checkpoint `opendde_v2_co.pt` (`bash scripts/download_opendde_data.sh --checkpoint opendde_v2_co.pt --skip-common --skip-search-database`) with `-n opendde_v2 --load_checkpoint_path "$OPENDDE_ROOT_DIR/checkpoint/opendde_v2_co.pt"`.
- Mark designed positions with `X` (`proteinChain`) or `N` (`rnaSequence` / `dnaSequence`) in `sequences`. Masked residues use generic backbone atoms (`N, CA, C, O` for protein) and have their MSA/template identity cleared automatically.
- Combine masked positions with `distance_constraint` (`opendde_v2`) or TFG epitope guidance (`constraint.epitope`) to direct loops or binders onto a target site.
- Decode sequences from the output `.cif` backbones with an external inverse-folding model such as SolubleMPNN, then refold and rank candidates with `opendde_v2`.

See [docs/design.md](docs/design.md) for concrete VHH CDR-H3, VH–VL CDR-H3+L3, and nucleic acid design cases.

## Minimal Finetuning

`runner/finetune.py` provides a minimal single-GPU finetuning entry point on custom `.cif`, `.cif.gz`, or `.pdb` structures:

```bash
docker run --rm \
  -v "$PWD":/workspace -w /workspace \
  -v /path/to/opendde_data:/opendde_data \
  -v /path/to/structures:/data/structures:ro \
  --gpus all \
  aurekaresearch/opendde:v2 python -m runner.finetune \
  -i /data/structures \
  -o ./finetune_output \
  -n opendde_v2 \
  --trainable diffusion \
  --steps 100 \
  --lr 1e-5
```

- `--trainable diffusion` (default) freezes the trunk and updates only the diffusion module; `--trainable all` also updates the trunk and distogram head.
- Finetuning runs without MSAs/templates and keeps `confidence_head` frozen; pass the same `-n` flag when loading `./finetune_output/finetuned.pt` via `--load_checkpoint_path`.
- Prefer standard mmCIF files for structures with missing residues (`.pdb` conversion renumbers residues sequentially).

## CLI Overview

```bash
opendde doctor                           # print environment diagnostics and install recommendations
python runner/batch_inference.py pred    # run inference (or `opendde pred` when installed)
python runner/batch_inference.py json    # convert PDB/CIF structures to OpenDDE JSON
python runner/batch_inference.py msa     # protein MSA preprocessing
python runner/batch_inference.py mt      # protein MSA + template preprocessing
python runner/batch_inference.py prep    # protein MSA + template + RNA MSA preprocessing
python runner/finetune.py                # minimal finetuning on PDB/CIF structures
```

Use `<command> --help` for command-specific options.

## Documentation

- [Inference instructions](docs/inference_instructions.md)
- [Docker installation](docs/docker_installation.md)
- [Input JSON format](docs/infer_json_format.md)
- [Constraints](docs/constraints.md)
- [TFG constraint guidance](docs/tfg_constraint_guidance.md)
- [Binder backbone design](docs/design.md)
- [MSA/template/RNA-MSA pipeline](docs/msa_template_pipeline.md)
- [Kernel options](docs/kernels.md)
- [Checkpoints](docs/checkpoints.md)
- [Supported models](docs/supported_models.md)
- [Tutorial](docs/tutorial.md)
- [Changelog](CHANGELOG.md) · [OpenDDE v2 release notes](docs/releases/2.0.0.md)

## Citation and Acknowledgements

If you use OpenDDE in your work, please cite this software and the related work:

```bibtex
@article{opendde2026,
  title={Folding, Reasoning, and Scaling with Open-source Drug Discovery Engine},
  author={{OpenDDE Project, Aureka AI Research}},
  journal={arXiv preprint arXiv:2607.03787},
  year={2026}
}
```

OpenDDE builds on ideas and components from the AlphaFold 3 ecosystem, including AlphaFold 3, Protenix, OpenFold, and ColabFold.

## License

| Component                                                                                              | License                                               |
| ------------------------------------------------------------------------------------------------------ | ----------------------------------------------------- |
| Inference codebase, tooling, documentation, and `opendde_v1` weights (`opendde.pt`, `opendde_abag.pt`) | [Apache-2.0](LICENSE)                                 |
| `opendde_v2` weights (`opendde_v2.pt`, `opendde_v2_co.pt`), their use, and model derivatives           | [OpenDDE-v2 Community License](LICENSE-OpenDDE-v2.md) |

Key points of the [OpenDDE-v2 Community License](LICENSE-OpenDDE-v2.md) for `opendde_v2` weights:

- Free for research, benchmarking, internal R&D, fine-tuning, and drug discovery/commercialization by organizations of any size, with no model license fee and no share of drug proceeds.
- Providing an **External Model Service** (hosted APIs, public inference websites, platforms, or commissioned third-party modeling/design services—including free public inference websites) requires a prior written agreement with Aureka (`ai@aureka.com`; zero-revenue-share agreements are available for free non-commercial research services).
- When a molecule to which `opendde_v2` made a material contribution enters a development pipeline, is transferred, or is commercialized, attribution and onward-transfer obligations apply under Sections 5–6.

The full texts in [LICENSE](LICENSE) and [LICENSE-OpenDDE-v2.md](LICENSE-OpenDDE-v2.md) govern.

## Partnership and Collaboration

![Hiring](assets/hiring.png)
