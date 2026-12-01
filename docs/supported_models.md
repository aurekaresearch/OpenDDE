# Supported Models

| Model name | MSA / Constraint / RNA MSA / Template | Model Parameters (M) | Default checkpoint | Weights license |
| --- | :---: | ---: | --- | --- |
| `opendde_v2` (default) | ✓ / ✓ / ✓ / ✓ | 1021 | `opendde_v2.pt` | [OpenDDE-v2 Community License](../LICENSE-OpenDDE-v2.md) |
| `opendde_v1` | ✓ / × / ✓ / ✓ | 656 | `opendde.pt` | [Apache-2.0](../LICENSE) |

Without `--load_checkpoint_path`, inference loads the default checkpoint of
the model from `$OPENDDE_ROOT_DIR/checkpoint/`.

## `opendde_v2`

The 512-channel architecture (`c_s = c_z = 512`, `c_z_pair_diffusion = 256`;
exact parameter count `1,021,060,914`; `2025-06-30` wwPDB data cutoff) and the
default model:

```bash
python runner/batch_inference.py pred -i examples/cofold/input.json -o ./output -n opendde_v2
```

It builds the constraint embedder: the job-level `distance_constraint` field
conditions the pair representation (see the
[README](../README.md#constraints) and
[`infer_json_format.md`](infer_json_format.md)).

## `opendde_v1`

The 384-channel architecture, with the defaults in
`opendde/config/model_base.py` (exact parameter count `655,791,538`; 2021-09-30
wwPDB data cutoff). It has
no constraint embedder, so `distance_constraint` is rejected.

```bash
python runner/batch_inference.py pred -i examples/cofold/input.json -o ./output -n opendde_v1
```

## Released Checkpoints

| Checkpoint | Model | License | Use case | Download |
| --- | --- | --- | --- | --- |
| `opendde_v2.pt` | `opendde_v2` | [OpenDDE-v2 Community License](../LICENSE-OpenDDE-v2.md) | General-purpose checkpoint, with distance-constraint conditioning. | [opendde_v2.pt](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v2/opendde_v2.pt) |
| `opendde_v2_co.pt` | `opendde_v2` | [OpenDDE-v2 Community License](../LICENSE-OpenDDE-v2.md) | Design-optimized v2 checkpoint for *de novo* binder and backbone design. | [opendde_v2_co.pt](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v2/opendde_v2_co.pt) |
| `opendde.pt` | `opendde_v1` | [Apache-2.0](../LICENSE) | General-purpose checkpoint. | [opendde.pt](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v1/opendde.pt) |
| `opendde_abag.pt` | `opendde_v1` | [Apache-2.0](../LICENSE) | ABAG-optimized checkpoint for antibody-antigen complexes. | [opendde_abag.pt](https://huggingface.co/aurekaresearch/OpenDDE/resolve/e37b53cd1a703bb96a51daa48981126721768369/checkpoints/v1/opendde_abag.pt) |

Checkpoint sizes and SHA-256 digests of the released checkpoints (release
revision `e37b53cd1a703bb96a51daa48981126721768369`):

| Checkpoint | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `opendde_v2.pt` | 2,043,703,343 | `7befb64c6007abc3c76bad105e9bb9ab44130eab937e82b85d4f65d4662fe492` |
| `opendde_v2_co.pt` | 2,043,716,810 | `230f9e30e3075ab31d8ccc8fabc27042b78f82d4c58202d435ddd5681c82c27d` |
| `opendde.pt` | 2,625,249,069 | `7b826620390afad877ee2babc6a4d0df81b94d3a0be030959853d6a7da0807cc` |
| `opendde_abag.pt` | 2,625,271,509 | `5cf37441ddef2a2f148b81dd4a218ad274f996fecaf17dec901ab6cf1351713d` |

Keep `opendde_v2_co.pt` under its released filename and pass it explicitly with
`-n opendde_v2 --load_checkpoint_path` for design runs; keep the ABAG-optimized
v1 checkpoint as `opendde_abag.pt` and pass it explicitly with
`-n opendde_v1 --load_checkpoint_path`.

Recommended inference defaults, which are also the
`python runner/batch_inference.py pred` CLI defaults:

- `model.N_cycle = 10`
- `sample_diffusion.N_step = 200`
- triangle kernels: `auto`

`constraint.contact`, `constraint.movable_chains` and `constraint.epitope` are
supported with every model via TFG (`--use_tfg_guidance true`); see
[`infer_json_format.md`](infer_json_format.md). Use `covalent_bonds` for
covalent links. Other `constraint` keys are rejected.
