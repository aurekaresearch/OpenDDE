import torch

from opendde.model.triangular.layers import skip_weight_init, trunc_normal_init_


def test_skip_weight_init_leaves_weights_untouched_and_restores_init():
    weights = torch.zeros(8, 8)
    with skip_weight_init():
        trunc_normal_init_(weights)
    assert torch.count_nonzero(weights) == 0

    trunc_normal_init_(weights)
    assert torch.count_nonzero(weights) > 0
