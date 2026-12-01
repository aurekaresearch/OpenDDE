# TFG Constraint Guidance

`constraint` fields in the input JSON (see
[`infer_json_format.md`](infer_json_format.md)) steer inference through
Training-Free Guidance (TFG). They work with any checkpoint, need
`--use_tfg_guidance true`, and change only the sampled coordinates; the trunk
and the weights are untouched.

## Two ways to apply `constraint.contact`

| Mode | When it runs | What it does |
| --- | --- | --- |
| Rigid-body guidance (default) | `--use_tfg_guidance true`, and `movable_chains` is given or the complex has exactly two chains | The `movable_chains` move as one rigid body until the contacts are met; no atom is displaced on its own. A move that adds a severe clash or does not lower the energy is refused. The atom restraint is switched off. |
| Atom restraint | `rigid.contact=off`, or a contact request without `movable_chains` on a complex with more than two chains | `UserDistanceRestraintPotential` pulls the listed atom pairs into their `[min_distance, max_distance]` window during sampling. Each atom moves independently, and a pair ends at the edge of its window. |

The settings below live under `sample_diffusion.guidance.rigid` (see
[Settings](#default-settings) for how to set them). `rigid.contact` is `auto` by
default: rigid-body guidance runs when TFG is
enabled and the input carries an epitope request or contact pairs it can apply,
and an input without a constraint is not touched. `on` forces it (the run stops
with an error if there is nothing to apply or TFG is off), `off` disables it, and
`control` keeps the TFG machinery but applies neither the atom restraint nor
rigid guidance; it is the matched control for an experiment.

`constraint.epitope` is applied only by rigid-body guidance: with
`rigid.contact=off` or `control`, or without `--use_tfg_guidance true`,
the run stops with an error.

## How rigid-body guidance runs

Both modes minimise one energy, `0.5 * ||violations||^2 + 10 * clash`, over rigid
motions of the moving chains. A sample whose request is already met is never
moved.

- **Refinement** is gradient descent on that energy for at most 40 iterations
  per call (at most 120 at the last diffusion step). Each iteration reduces the
  atomic gradient to one translation and one rotation about the centroid, tries
  ten step sizes (1, 1/2, ..., 1/512) at once, and accepts the first that lowers
  the energy without creating a severe overlap. The call ends early when no
  sample accepts a step.
- **Coarse search** scores a fixed set of candidate poses and keeps the lowest
  energy one without a severe overlap if it improves on the current pose:
  1,500 poses for a contact request, 4,440 for an epitope on one chain (2,880 on
  several chains).
- **Early pass** (`rigid.early_*`): at the scheduled steps the
  denoiser's clean estimate is refined, searched for the samples that still miss
  the request, and refined again; the sampler continues from the corrected
  estimate.
- **Late pass** (`rigid.late_*`): on the sampled state, a coarse search at step
  `late_start` and at the last step, and a refinement at every step from
  `late_start` on that is a multiple of `late_every`, and at the last step.

## Default settings

The defaults were tuned with `--use_tfg_guidance true`, `--dtype bf16`, 10
recycles, the default 200 diffusion steps and 5 samples per seed, with TF32
off. Inference defaults to `--dtype bf16` with TF32 on; pass
`--dtype bf16 --enable_tf32 false` to match the tuned setting. The step numbers below assume 200 diffusion steps. Every
setting is a key of `sample_diffusion.guidance.rigid`: pass
`--tfg_rigid KEY=VALUE` (repeatable) to `runner/batch_inference.py`, or
`--sample_diffusion.guidance.rigid.KEY VALUE` to `runner/inference.py`.

| Key | Default | Meaning |
| --- | --- | --- |
| `contact` | `auto` | see above |
| `late_pass`, `late_start`, `late_every` | `true`, `190`, `2` | late pass: coarse search at step 190 and the last step, refinement at every step from 190 that is a multiple of 2 and at the last step (a start beyond the run is the last step) |
| `early_pass`, `early_start`, `early_every`, `early_last` | `true`, `100`, `3`, `189` | early pass on the denoiser's clean estimate: steps 100, 103, ..., 187 (steps beyond the run are skipped, so a run of 100 steps or fewer has no early pass) |
| `core` | `auto` | accelerated kernels, see below |

`early_pass=false` turns the early pass off and `late_pass=false` the late pass.

## Kernel switches

Rigid-body guidance has two implementations of the same refinement and search
(`opendde/tfg/rigid_core.py`). The torch implementation runs on any device: the
clash terms come from a cell grid of the fixed group that lists only the atom
pairs within the overlap cutoff, and the coarse search skips a candidate whose
contact energy alone already rules it out. The accelerated core uses Triton
kernels and a provable shortlist, and needs a CUDA GPU. Both give the same poses
up to fp32 rounding in their sums.

| Key | Values (default first) | Meaning |
| --- | --- | --- |
| `core` | `auto`, `on`, `off`, `check` | `auto` uses the accelerated core when a CUDA device and Triton are available and the torch implementation otherwise, without a warning; `on` does the same but warns when the core cannot be used and falls back to torch when the core raises; `off` runs torch only; `check` runs both, returns the torch result and logs the parity (`EPITOPE_GUIDANCE core parity`, `RIGID_CONTACT core parity`). |

The kernels reproduce the summation order of `torch.cdist`; when the installed
PyTorch orders it differently, guidance uses the torch implementation and logs
the reason once. Rigid-body guidance runs
with TF32 matmul off whatever `--enable_tf32` says: its moves are judged against
hard distance gates that TF32 rounding would blur.

## Not covered

Step counts other than 200 have not been validated for these modes.
