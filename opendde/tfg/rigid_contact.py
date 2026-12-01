"""Rigid-body contact guidance: move a chain group as one body until requested atom pairs
lie inside their distance windows.

All updates are proper rigid transformations of the moving group. A backtracking gate
rejects new severe interchain overlaps; existing overlaps may only decrease, and a
sample whose contacts all lie inside their windows is left untouched. The contact term
(rigid_core.PairTerm) and the candidate poses of the coarse search are defined here; the
refinement, the search and the choice of implementation are rigid_core's.
"""

import math

import torch

from opendde.data.constants import rdkit_vdws
from opendde.tfg import rigid_core
from opendde.tfg.clash_grid import skew_matrix
from opendde.utils.logger import get_logger

logger = get_logger(__name__)

# Coarse search: 25 approach directions (outward from the fixed group at the contacts,
# then 24 Fibonacci-sphere axes) x 12 turns x 5 stand-offs around a Kabsch fit of the
# constrained atoms; candidate p = (normal * 12 + turn) * 5 + radius.
_RADII = (5.5, 7.5, 10.0, 15.0, 20.0)
_TURNS = tuple(i * math.pi / 6 for i in range(12))
_NORMALS = 25
_CANDIDATES = _NORMALS * len(_TURNS) * len(_RADII)


def contact_groups(coords, feats):
    """Atom indices of the group that moves, of everything held fixed, and the
    per-contact atom pair split across the two.

    An explicit ``user_rigid_movable_atom`` mask names the moving chains, which
    is how a Fab moves as one body: heavy and light chain travel together and
    every other chain, ligand or copy stays put. Without that mask exactly two
    chains are supported and the one holding the second atom of each contact moves.
    """
    idx = feats["user_distance_restraint_index"]
    mask = feats.get("user_rigid_movable_atom")
    if mask is not None and mask.numel() != 0:
        # Only an absent or empty mask may fall back; a malformed one is an error,
        # because falling back would silently move the wrong chain.
        if mask.ndim != 1 or mask.numel() != coords.shape[-2]:
            raise ValueError(
                "user_rigid_movable_atom must be a 1-D mask over %d atoms, got shape %s"
                % (coords.shape[-2], tuple(mask.shape))
            )
        mask = mask.to(torch.bool)
        if not mask.any() or mask.all():
            raise ValueError("movable_chains must name some but not all atoms.")
        moving_ids = torch.where(mask)[0]
        fixed_ids = torch.where(~mask)[0]
        left_moves = mask[idx[0]]
        right_moves = mask[idx[1]]
        if bool((left_moves == right_moves).any()):
            raise ValueError(
                "Every contact must join one atom of the moving group to one fixed atom."
            )
        mov_atoms = torch.where(left_moves, idx[0], idx[1])
        fix_atoms = torch.where(left_moves, idx[1], idx[0])
        return fixed_ids, moving_ids, fix_atoms, mov_atoms
    atom_chain = feats["asym_id"][feats["atom_to_token_idx"]]
    left = torch.unique(atom_chain[idx[0]])
    right = torch.unique(atom_chain[idx[1]])
    if left.numel() != 1 or right.numel() != 1 or left.item() == right.item():
        raise ValueError("Rigid contact requires contacts between two distinct chains.")
    if torch.unique(atom_chain).numel() != 2:
        raise ValueError(
            "Rigid contact without movable_chains supports exactly two chains."
        )
    fixed_ids = torch.where(atom_chain == left.item())[0]
    moving_ids = torch.where(atom_chain == right.item())[0]
    return fixed_ids, moving_ids, idx[0], idx[1]


def intervention_schedule(num_steps, start=190, every=2):
    """Steps of the late pass: coarse search at ``start`` (at most the last step) and the
    last step, refinement at every multiple of ``every`` from ``start`` on and at the
    last step."""
    last = num_steps - 1
    start = min(start, last)
    coarse = sorted({start, last})
    refine = sorted({i for i in range(start, num_steps) if i % every == 0} | {last})
    return coarse, refine


def _contact_setup(coords, feats):
    """The two groups, the contact term and the radii."""
    fixed_ids, moving_ids, fix_atoms, mov_atoms = contact_groups(coords, feats)
    n_atom = coords.shape[-2]
    fixed_lookup = torch.full((n_atom,), -1, device=coords.device, dtype=torch.long)
    fixed_lookup[fixed_ids] = torch.arange(len(fixed_ids), device=coords.device)
    moving_lookup = torch.full((n_atom,), -1, device=coords.device, dtype=torch.long)
    moving_lookup[moving_ids] = torch.arange(len(moving_ids), device=coords.device)
    radii = torch.as_tensor(rdkit_vdws, device=coords.device, dtype=torch.float32)
    element = feats["ref_element"].argmax(-1)
    if (element == 0).any():
        raise ValueError("Rigid contact expects heavy-atom input; hydrogen found.")
    fixed = coords[:, fixed_ids].float()
    term = rigid_core.PairTerm(
        fixed,
        moving_lookup[mov_atoms],
        fixed_lookup[fix_atoms],
        feats["user_distance_restraint_lower_bound"],
        feats["user_distance_restraint_upper_bound"],
    )
    return dict(
        fixed_ids=fixed_ids,
        moving_ids=moving_ids,
        fix_atoms=fix_atoms,
        mov_atoms=mov_atoms,
        fixed=fixed,
        moving=coords[:, moving_ids].float(),
        ra=radii[element[moving_ids]],
        rb=radii[element[fixed_ids]],
        term=term,
    )


@rigid_core.tf32_off()
@torch.no_grad()
def refine_rigid_contact(coords, feats, iterations=40, core="auto"):
    """Rigid refinement of the moving group towards the contact windows; ``core``
    (sample_diffusion.guidance.rigid.core) selects the implementation."""
    if coords.ndim != 3:
        raise ValueError("Rigid contact requires [sample, atom, xyz].")
    if feats["user_distance_restraint_index"].numel() == 0:
        return coords
    setup = _contact_setup(coords, feats)

    def run(accelerated):
        new, accepted, info = rigid_core.refine(
            setup["moving"],
            setup["ra"],
            setup["fixed"],
            setup["rb"],
            setup["term"],
            iterations=iterations,
            accelerated=accelerated,
        )
        result = coords.clone()
        result[:, setup["moving_ids"]] = new.to(coords.dtype)
        logger.info(
            "RIGID_CONTACT refine energy %s -> %s; mean_distance %s -> %s; accepted %s",
            info["first_energy"].tolist(),
            info["final_energy"].tolist(),
            info["aux_first"].mean(-1).tolist(),
            info["aux_final"].mean(-1).tolist(),
            accepted.tolist(),
        )
        return result

    return rigid_core.dispatch("RIGID_CONTACT", "refine", run, coords, core)


def _candidates(coords, setup):
    """The candidate poses of the coarse search: place(p) builds candidate p for every
    sample and transforms() gives all of them as (R, t) for the accelerated search."""
    dev = coords.device
    S = coords.shape[0]
    fixed, moving = setup["fixed"], setup["moving"]
    source = coords[:, setup["mov_atoms"]].float()
    target = coords[:, setup["fix_atoms"]].float()
    sc = source.mean(1, keepdim=True)
    tc = target.mean(1, keepdim=True)
    u, _, vh = torch.linalg.svd(torch.bmm((source - sc).transpose(1, 2), target - tc))
    diag = torch.eye(3, device=dev).expand(S, 3, 3).clone()
    diag[:, 2, 2] = torch.det(torch.bmm(u, vh))
    fit = torch.bmm(torch.bmm(u, diag), vh)
    fitted = torch.bmm(moving - sc, fit)
    outward = (tc - fixed.mean(1, keepdim=True)).squeeze(1)
    outward /= torch.linalg.vector_norm(outward, dim=-1, keepdim=True).clamp_min(1e-6)
    normals = [outward]
    for i in range(_NORMALS - 1):
        z = 1 - 2 * (i + 0.5) / (_NORMALS - 1)
        phi = i * math.pi * (3 - math.sqrt(5))
        rad = math.sqrt(1 - z * z)
        normals.append(
            torch.tensor(
                [rad * math.cos(phi), rad * math.sin(phi), z], device=dev
            ).expand(S, 3)
        )
    normals = torch.stack(normals, dim=1)  # [S, 25, 3]
    radius = torch.tensor(_RADII, device=dev, dtype=torch.float32)
    turns = torch.tensor(_TURNS, device=dev, dtype=torch.float32)

    def place(p):
        n_idx, k_idx, r_idx = p // 60, (p // 5) % 12, p % 5
        normal = normals[:, n_idx]
        rotation = torch.linalg.matrix_exp(skew_matrix(normal * turns[k_idx]))
        return torch.bmm(fitted, rotation.transpose(1, 2)) + (
            tc + radius[r_idx] * normal[:, None]
        )

    def transforms():
        rots = torch.stack(
            [torch.linalg.matrix_exp(skew_matrix(normals * turn)) for turn in _TURNS],
            dim=2,
        )  # [S,25,12,3,3]
        total = torch.matmul(fit[:, None, None], rots.transpose(-1, -2))
        R = (
            total.transpose(-1, -2)[:, :, :, None]
            .expand(S, _NORMALS, 12, 5, 3, 3)
            .reshape(S, _CANDIDATES, 3, 3)
            .contiguous()
        )
        offset = torch.matmul(sc[:, None, None], total).squeeze(-2)
        shift = tc[:, None] + radius[None, None, :, None] * normals[:, :, None, :]
        t = (shift[:, :, None] - offset[:, :, :, None]).reshape(S, _CANDIDATES, 3)
        return R, t.contiguous()

    return place, transforms


@rigid_core.tf32_off()
@torch.no_grad()
def search_rigid_contact(coords, feats, core="auto"):
    """Deterministic coarse pose search using only the supplied contact pairs: whole-group
    poses on spheres around the contacts. Candidates with a severe interchain overlap
    are rejected and the best remaining one replaces the current pose only if it has a
    lower energy; no native structure or confidence is used. Samples already inside
    every contact window are never moved, so when all are the search is skipped;
    ``core`` selects the implementation."""
    setup = _contact_setup(coords, feats)
    term = setup["term"]
    entry_d = torch.linalg.vector_norm(
        coords[:, setup["mov_atoms"]].float() - coords[:, setup["fix_atoms"]].float(),
        dim=-1,
    )
    satisfied = ((entry_d >= term.lower - 1e-6) & (entry_d <= term.upper + 1e-6)).all(
        -1
    )
    if bool(satisfied.all()):
        return coords
    place, transforms = _candidates(coords, setup)

    def run(accelerated):
        out = rigid_core.search(
            setup["moving"],
            setup["ra"],
            setup["fixed"],
            setup["rb"],
            term,
            place,
            _CANDIDATES,
            satisfied,
            transforms=transforms,
            accelerated=accelerated,
        )
        best = out["best"]
        chosen = setup["moving"].clone()
        for p in sorted(set(best[best >= 0].tolist())):
            chosen = torch.where((best == p)[:, None, None], place(p), chosen)
        result = coords.clone()
        result[:, setup["moving_ids"]] = chosen.to(coords.dtype)
        logger.info(
            "RIGID_CONTACT coarse search satisfied=%s candidates=%d winner=%s "
            "energy %s -> %s %s",
            satisfied.tolist(),
            _CANDIDATES,
            best.tolist(),
            out["entry_energy"].tolist(),
            out["best_energy"].tolist(),
            out["stats"],
        )
        return result

    return rigid_core.dispatch("RIGID_CONTACT", "search", run, coords, core)
