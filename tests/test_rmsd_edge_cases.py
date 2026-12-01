import torch

from opendde.metrics.rmsd import align_pred_to_true, partially_aligned_rmsd, rmsd


def test_rmsd_zero_mask_returns_zero():
    pred = torch.zeros(1, 2, 3)
    true = torch.zeros(1, 2, 3)
    mask = torch.zeros(1, 2)
    result = rmsd(pred, true, mask=mask, reduce=False)
    assert torch.equal(result, torch.zeros_like(result))


def test_align_pred_to_true_handles_mixed_zero_weight_batch():
    pred = torch.tensor(
        [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        ]
    )
    true = torch.tensor(
        [
            [[9.0, 9.0, 9.0], [8.0, 8.0, 8.0]],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        ]
    )
    atom_mask = torch.tensor([[0.0, 0.0], [1.0, 1.0]])

    _, rot, translate = align_pred_to_true(pred, true, atom_mask=atom_mask)

    assert torch.equal(rot[0], torch.eye(3))
    assert torch.equal(translate[0], torch.zeros_like(translate[0]))


def test_partially_aligned_rmsd_empty_partition_returns_zero():
    pred = torch.zeros(1, 2, 3)
    true = torch.zeros(1, 2, 3)
    align_mask = torch.tensor([[1.0, 1.0]])
    atom_mask = torch.tensor([[1.0, 1.0]])

    aligned_rmsd, unaligned_rmsd, *_ = partially_aligned_rmsd(
        pred, true, align_mask, atom_mask, reduce=False
    )

    assert torch.equal(aligned_rmsd, torch.zeros_like(aligned_rmsd))
    assert torch.equal(unaligned_rmsd, torch.zeros_like(unaligned_rmsd))
