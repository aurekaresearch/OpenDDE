# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
import os

import torch

os.environ["LAYERNORM_TYPE"] = "torch"
from opendde.model.modules.transformer import AtomAttentionEncoder


def test_windowed_atom_pair_update_leaves_the_cached_pair_untouched():
    """Inference passes the diffusion cache's p_lm to every denoising step; the
    windowed (no-grad) update must return a new tensor and match the dense one."""
    torch.manual_seed(0)
    encoder = AtomAttentionEncoder(
        has_coords=True, c_token=16, c_atom=8, c_atompair=4, c_s=16, c_z=8
    )
    n_windows, n_queries, n_keys = 70, 32, 128  # two window chunks of 64
    # Shapes as in the diffusion module: one leading sample-broadcast dimension.
    p_lm = torch.randn(1, n_windows, n_queries, n_keys, 4)
    c_l_q = torch.randn(1, n_windows, n_queries, 8)
    c_l_k = torch.randn(1, n_windows, n_keys, 8)
    cached = p_lm.clone()

    encoder.eval()
    with torch.no_grad():
        windowed = encoder._add_atom_single_context_and_mlp(p_lm, c_l_q, c_l_k)
        encoder.train()
        dense = encoder._add_atom_single_context_and_mlp(p_lm, c_l_q, c_l_k)

    assert torch.equal(p_lm, cached)
    torch.testing.assert_close(windowed, dense)
