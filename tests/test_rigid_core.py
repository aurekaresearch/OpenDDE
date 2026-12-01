"""The torch implementation of rigid_core against dense references (CPU)."""

import pytest
import torch

from opendde.tfg import clash_grid, rigid_core


def clouds(samples=3, moving=150, fixed=400, seed=0):
    g = torch.Generator().manual_seed(seed)
    B = torch.rand(samples, fixed, 3, generator=g) * 30.0
    X = torch.rand(samples, moving, 3, generator=g) * 12.0 + torch.tensor(
        [9.0, 9.0, 24.0]
    )
    ra = 1.5 + 0.4 * torch.rand(moving, generator=g)
    rb = 1.5 + 0.4 * torch.rand(fixed, generator=g)
    return X, ra, B, rb


def dense_terms(X, ra, B, rb, X_old=None):
    """Clash terms over the full pair matrix."""
    rsum = ra[:, None] + rb[None, :]
    d = torch.cdist(X, B, compute_mode="donot_use_mm_for_euclid_dist").clamp_min(1e-6)
    overlap = torch.relu(0.85 * rsum - d)
    clash = overlap.double().square().sum((-2, -1))
    depth = torch.relu(0.75 * rsum - d).amax((-2, -1))
    coeff = torch.where(d > 1e-6, -20.0 * overlap / d, torch.zeros_like(d))
    grad = coeff.sum(-1, keepdim=True) * X - torch.bmm(coeff, B)
    new = None
    if X_old is not None:
        d_old = torch.cdist(X_old, B, compute_mode="donot_use_mm_for_euclid_dist")
        new = (
            ((d < 0.75 * rsum) & (d_old.clamp_min(1e-6) >= 0.75 * rsum)).any(-1).any(-1)
        )
    return clash.float(), depth, new, grad


def test_grid_clash_terms_match_the_dense_pair_matrix():
    X, ra, B, rb = clouds()
    X_old = X + 1.5
    field = clash_grid.GridClashField(B, rb, ra)
    clash, depth, new, grad = field.run(X[:, None], X_old, with_grad=True)
    ref_clash, ref_depth, ref_new, ref_grad = dense_terms(X, ra, B, rb, X_old)
    assert bool((ref_clash > 0).all()) and bool(ref_new.any())
    torch.testing.assert_close(clash[:, 0], ref_clash, rtol=1e-5, atol=0)
    assert torch.equal(depth[:, 0], ref_depth)
    assert torch.equal(new[:, 0], ref_new)
    torch.testing.assert_close(grad[:, 0], ref_grad, rtol=1e-4, atol=1e-4)


def test_grid_clash_terms_of_poses_far_from_the_fixed_group_are_zero():
    X, ra, B, rb = clouds()
    field = clash_grid.GridClashField(B, rb, ra)
    clash, depth, new, grad = field.run((X + 100.0)[:, None], X, with_grad=True)
    assert not bool(clash.any() or depth.any() or new.any() or grad.any())


def test_search_picks_the_first_lowest_energy_clash_free_candidate():
    X, ra, B, rb = clouds(samples=2)
    # moving atom 0 is pulled to within 4 A of fixed atom 0
    one = torch.tensor([0])
    term = rigid_core.PairTerm(B, one, one, torch.tensor([0.0]), torch.tensor([4.0]))
    g = torch.Generator().manual_seed(3)
    shifts = torch.randn(40, 3, generator=g) * 6.0
    shifts[7] = shifts[3]  # a tie: the earlier candidate must win

    def place(p):
        return X + shifts[p]

    satisfied = torch.tensor([False, True])
    out = rigid_core.search(X, ra, B, rb, term, place, len(shifts), satisfied)

    ce, depth, _, _ = dense_terms(X, ra, B, rb)
    best_e = torch.where(depth > 0, torch.inf, term.search_exact(X) + 10.0 * ce)
    best = -1
    for p in range(len(shifts)):
        Y = place(p)
        ce, depth, _, _ = dense_terms(Y, ra, B, rb)
        energy = term.search_exact(Y) + 10.0 * ce
        if depth[0] <= 0 and energy[0] < best_e[0]:
            best, best_e[0] = p, energy[0]
    assert int(out["best"][0]) == best and best != -1
    assert float(out["best_energy"][0]) == pytest.approx(float(best_e[0]), rel=1e-5)
    assert int(out["best"][1]) == -1  # satisfied samples are not moved
