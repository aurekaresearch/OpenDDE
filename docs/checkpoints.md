# Checkpoints

Released checkpoints, their download links and digests are listed in
[supported_models.md](./supported_models.md).

## Loading weights for inference

```bash
python runner/batch_inference.py pred \
  -i examples/cofold/input.json \
  -o ./output \
  -n opendde_v2 \
  --load_checkpoint_path /absolute/path/to/opendde_v2.pt
```

Without `--load_checkpoint_path`, inference loads the default checkpoint of
`--model_name` from `$OPENDDE_ROOT_DIR/checkpoint/` (`opendde_v2.pt` or
`opendde.pt`). Pass the checkpoint that matches the model: the load is strict.

## Checkpoint formats

A versioned checkpoint (`format_version: 2`) stores the raw weights under
`model` and the EMA weights under `ema_model`; inference loads the EMA weights
and drops the conditioning modules that inference does not use. A released or
unversioned checkpoint stores a single weight set under `model`, which
inference loads as is.

Loading is strict (`load_strict=True`): it does not translate renamed fields or
invent missing parameters.
