# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
"""Model registry for inference.

Each entry overrides the defaults in model_base.py (2021-09-30 wwPDB data
cutoff).

| Model Name  |  MSA/Constraint/RNA MSA/Template | Model Parameters (M) |
|-------------|----------------------------------|----------------------|
| `opendde_v1` |      ✓ / × / ✓ / ✓              |       656            |
| `opendde_v2` |      ✓ / ✓ / ✓ / ✓              |       1021           |

`opendde_v2`, the 512-channel architecture, is the default model.
"""

from typing import Any

DEFAULT_MODEL_NAME = "opendde_v2"

model_configs: dict[str, dict[str, Any]] = {
    # opendde_v1 is the base config in model_base.py.
    "opendde_v1": {},
    # The 512-channel architecture.
    "opendde_v2": {
        "c_s": 512,
        "c_z": 512,
        # Builds the trained constraint embedder so `distance_constraint`
        # inputs condition the pair representation.
        "constraint_embedder": True,
        "model": {"diffusion_module": {"c_z_pair_diffusion": 256}},
    },
}
