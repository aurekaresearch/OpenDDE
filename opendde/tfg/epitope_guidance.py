"""Epitope-only rigid guidance: move the antibody as one body until at least K of the
requested antigen residues are in heavy-atom contact with its binding face.

The request is what a user has when only the antigen epitope is known (typically from a patent):
antigen residues, no antibody-side residue and no pairing. Nothing is read from a deposited structure and
no antibody pose is assumed; every geometric quantity comes from the coordinates the sampler holds.

  reached   an epitope residue is reached when a heavy atom of it is within GATE of a heavy atom of the paratope
            (the paratope is the set of heavy atoms of the binding-face residues of the moving chains)
  request   at least K of the n distinct epitope residues are reached, K = max(1, ceil(min_fraction * n))
  energy    0.5 * sum over the K epitope residues currently closest to the paratope of relu(d_e - TARGET)^2
            (rigid_core.GroupMinTerm) plus the soft clash term; TARGET sits inside the gate so that a pose that just
            satisfies the energy stays inside it after small changes
  updates   proper rigid transformations of the moving group only, by rigid_core's refinement and search (shared with
            the contact mode); a move is refused if it adds a severe clash or does not lower the energy
  skip      a sample that already meets the request is not touched

The candidate grids and constants below are fixed by design.
Status per sample: already_satisfied_skipped, delivered, partial, search_failed.
"""

import functools
import math
import traceback

import torch

from opendde.data.constants import rdkit_vdws
from opendde.tfg import rigid_core
from opendde.tfg.rigid_core import GATE
from opendde.utils.logger import get_logger

logger = get_logger(__name__)

NORMAL_RADIUS = 12.0
TILT_DEGREES = 15.0
TILT_AZIMUTHS = 12
FIBONACCI_AXES = 24
SPINS = 24
STANDOFFS = (2.0, 4.0, 6.0, 9.0, 12.0)
TIP_FRACTION = 0.1  # the anchor is the mean of the TIP_FRACTION of paratope atoms that reach furthest along the binding-face direction
PATCH_FRACTION = 0.10
PATCH_MINIMUM = 100


def _traced(fn):
    """Log the full traceback of a failure inside the guidance before it propagates: the
    sampler wrapper keeps only the message."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception:
            logger.error(
                "EPITOPE_GUIDANCE failure in %s:\n%s",
                fn.__name__,
                traceback.format_exc(),
            )
            raise

    return wrapper


def active(feats):
    """True when the request carries an epitope."""
    return feats.get("user_epitope_atom_index") is not None


def _guard(coords):
    if coords.dtype != torch.float32:
        raise ValueError(
            "epitope guidance requires float32 coordinates, got %s: the request is checked on the returned coordinates and a cast can move an atom across the gate."
            % coords.dtype
        )
    if not bool(torch.isfinite(coords).all()):
        raise ValueError(
            "non-finite coordinates reached the epitope guidance; this is a failure of the sampler, not an unreachable request."
        )


def groups(coords, feats):
    """Atom-index bookkeeping shared by search and refinement."""
    mask = feats.get("user_rigid_movable_atom")
    if mask is None or mask.numel() != coords.shape[-2] or mask.ndim != 1:
        raise ValueError(
            "epitope guidance needs user_rigid_movable_atom over all %d atoms."
            % coords.shape[-2]
        )
    mask = mask.to(torch.bool).to(coords.device)
    if not mask.any() or mask.all():
        raise ValueError("movable_chains must name some but not all atoms.")
    moving_ids = torch.where(mask)[0]
    fixed_ids = torch.where(~mask)[0]
    n_atom = coords.shape[-2]
    fixed_lookup = torch.full((n_atom,), -1, device=coords.device, dtype=torch.long)
    fixed_lookup[fixed_ids] = torch.arange(len(fixed_ids), device=coords.device)
    moving_lookup = torch.full((n_atom,), -1, device=coords.device, dtype=torch.long)
    moving_lookup[moving_ids] = torch.arange(len(moving_ids), device=coords.device)
    epi = feats["user_epitope_atom_index"].to(coords.device)
    valid = epi >= 0
    epi_local = torch.where(
        valid, fixed_lookup[epi.clamp_min(0)], torch.full_like(epi, -1)
    )
    if bool((epi_local[valid] < 0).any()):
        raise ValueError("an epitope atom lies in the movable group.")
    para_ids = torch.where(feats["user_epitope_paratope_atom"].to(coords.device))[0]
    para_local = moving_lookup[para_ids]
    if para_local.numel() == 0 or bool((para_local < 0).any()):
        raise ValueError(
            "the paratope must be a non-empty subset of the movable group."
        )
    k = int(feats["user_epitope_k"].reshape(-1)[0])
    if not 1 <= k <= epi.shape[0]:
        raise ValueError("K=%d is outside 1..%d." % (k, epi.shape[0]))
    return fixed_ids, moving_ids, epi_local, valid, para_local, k


def reached_count(d):
    return (d <= GATE).sum(-1)


def _status(entry_ok, final_ok, moved):
    out = []
    for e, f, m in zip(entry_ok.tolist(), final_ok.tolist(), moved.tolist()):
        out.append(
            "already_satisfied_skipped"
            if e
            else ("delivered" if f else ("partial" if m else "search_failed"))
        )
    return out


def _helper_axis(v):
    """A coordinate axis that is not (nearly) parallel to each row of v [S,3]: x unless
    |v_x| > 0.9, then y. Selected with torch.where rather than boolean-mask assignment."""
    x = torch.tensor([1.0, 0.0, 0.0], device=v.device, dtype=v.dtype).expand_as(v)
    y = torch.tensor([0.0, 1.0, 0.0], device=v.device, dtype=v.dtype).expand_as(v)
    return torch.where((v[:, 0].abs() > 0.9)[:, None], y, x)


def _rotation_aligning(a, b):
    """Rotation matrices [S,3,3] taking unit vectors a to unit vectors b, exactly
    orthogonal with determinant 1.

    Built as a rotation about the unit axis a x b by atan2(|a x b|, a . b), in double
    precision. The closed form with 1/(1 + a.b) loses orthogonality when a.b is close to
    -1 (determinant 0.948 at a 0.1 degree deviation from antiparallel), so it is not
    used; parallel and antiparallel vectors, where the axis is undefined, are handled
    explicitly."""
    a64, b64 = a.double(), b.double()
    a64 = a64 / torch.linalg.vector_norm(a64, dim=-1, keepdim=True).clamp_min(1e-12)
    b64 = b64 / torch.linalg.vector_norm(b64, dim=-1, keepdim=True).clamp_min(1e-12)
    v = torch.linalg.cross(a64, b64, dim=-1)
    s_ = torch.linalg.vector_norm(v, dim=-1)
    c = (a64 * b64).sum(-1)
    theta = torch.atan2(s_, c)
    helper = _helper_axis(a64)
    perp = torch.linalg.cross(a64, helper, dim=-1)
    perp = perp / torch.linalg.vector_norm(perp, dim=-1, keepdim=True).clamp_min(1e-12)
    degenerate = s_ < 1e-9  # parallel (theta = 0) or antiparallel (theta = pi)
    axis = torch.where(degenerate[:, None], perp, v / s_.clamp_min(1e-300)[:, None])
    theta = torch.where(
        degenerate,
        torch.where(c < 0, torch.full_like(theta, math.pi), torch.zeros_like(theta)),
        theta,
    )
    return _rotation_about(axis, theta).to(a.dtype)


def _rotation_about(axis, angle):
    """Rotation matrices [S,3,3] about unit axes [S,3] by angles [S] (or scalar); computed
    in double precision."""
    dtype_out = axis.dtype
    axis = axis.double()
    axis = axis / torch.linalg.vector_norm(axis, dim=-1, keepdim=True).clamp_min(1e-12)
    s = axis.shape[0]
    angle = torch.as_tensor(angle, device=axis.device, dtype=torch.float64).expand(s)
    skew = torch.zeros(s, 3, 3, device=axis.device, dtype=torch.float64)
    skew[:, 0, 1], skew[:, 0, 2] = -axis[:, 2], axis[:, 1]
    skew[:, 1, 0], skew[:, 1, 2] = axis[:, 2], -axis[:, 0]
    skew[:, 2, 0], skew[:, 2, 1] = -axis[:, 1], axis[:, 0]
    eye = torch.eye(3, device=axis.device, dtype=torch.float64).expand(s, 3, 3)
    rot = (
        eye
        + torch.sin(angle)[:, None, None] * skew
        + (1 - torch.cos(angle))[:, None, None] * torch.bmm(skew, skew)
    )
    return rot.to(dtype_out)


def approach_axes(fixed, fixed_chain, epi_local, valid, centroid):
    """Unit approach directions [A, S, 3] pointing away from the antigen at the epitope,
    and a note on what was used.

    For an epitope on ONE chain: the outward local normal (smallest principal axis of
    the heavy atoms of that chain within NORMAL_RADIUS of the epitope centroid, oriented
    away from the chain centroid) plus TILT_AZIMUTHS tilts of TILT_DEGREES around it; a
    sample whose normal is degenerate uses the chain-centroid-to-epitope direction (or
    +z) in its place, per sample, so a sample never depends on the others in its batch.
    FIBONACCI_AXES Fibonacci-sphere axes are always added. An epitope on several chains
    gets only the Fibonacci axes."""
    s = fixed.shape[0]
    device, dtype = fixed.device, fixed.dtype
    axes = []
    note = "fibonacci_only"
    slot_atoms = epi_local[valid]
    chains = torch.unique(fixed_chain[slot_atoms])
    if chains.numel() == 1:
        pool = fixed[:, fixed_chain == chains[0]]
        near = (
            torch.linalg.vector_norm(pool - centroid[:, None], dim=-1) <= NORMAL_RADIUS
        )
        ok = near.sum(-1) >= 10
        w = near.to(dtype)
        cnt = w.sum(-1, keepdim=True).clamp_min(1.0)
        mean = (pool * w[..., None]).sum(1) / cnt
        diff = (pool - mean[:, None]) * w[..., None]
        cov = torch.bmm(diff.transpose(1, 2), diff) / cnt[..., None]
        evals, evecs = torch.linalg.eigh(cov)
        normal = evecs[:, :, 0]
        outward = centroid - pool.mean(1)
        sign = torch.sign((normal * outward).sum(-1))
        sign = torch.where(sign == 0, torch.ones_like(sign), sign)
        normal = normal * sign[:, None]
        finite = torch.isfinite(normal).all(-1)
        ok = ok & finite & (evals[:, 1] > 1e-6)
        # per-sample fallback: a sample whose local normal is degenerate uses the
        # direction from the chain centroid to the epitope, (or +z if that fails too); the
        # other samples of the batch keep their own normals, so a sample never depends on
        # the others
        fallback = outward / torch.linalg.vector_norm(
            outward, dim=-1, keepdim=True
        ).clamp_min(1e-12)
        bad_fb = ~torch.isfinite(fallback).all(-1) | (
            torch.linalg.vector_norm(outward, dim=-1) < 1e-6
        )
        fallback = torch.where(
            bad_fb[:, None],
            torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype).expand_as(
                fallback
            ),
            fallback,
        )
        base = torch.where(
            ok[:, None],
            normal
            / torch.linalg.vector_norm(normal, dim=-1, keepdim=True).clamp_min(1e-9),
            fallback,
        )
        helper = _helper_axis(base)
        e1 = torch.linalg.cross(base, helper, dim=-1)
        e1 = e1 / torch.linalg.vector_norm(e1, dim=-1, keepdim=True).clamp_min(1e-9)
        e2 = torch.linalg.cross(base, e1, dim=-1)
        axes.append(base)
        theta = math.radians(TILT_DEGREES)
        for i in range(TILT_AZIMUTHS):
            phi = 2.0 * math.pi * i / TILT_AZIMUTHS
            axes.append(
                math.cos(theta) * base
                + math.sin(theta) * (math.cos(phi) * e1 + math.sin(phi) * e2)
            )
        note = (
            "normal+tilts+fibonacci"
            if bool(ok.all())
            else "normal+tilts+fibonacci(fallback_normal_for_samples=%s)"
            % torch.where(~ok)[0].tolist()
        )
    else:
        note = "fibonacci_only(cross_chain_epitope)"
    for i in range(FIBONACCI_AXES):
        z = 1 - 2 * (i + 0.5) / FIBONACCI_AXES
        phi = i * math.pi * (3 - math.sqrt(5))
        r = math.sqrt(1 - z * z)
        axes.append(
            torch.tensor(
                [r * math.cos(phi), r * math.sin(phi), z], device=device, dtype=dtype
            ).expand(s, 3)
        )
    return axes, note


def _setup(coords, feats):
    """The two groups, the radii and the epitope term."""
    _guard(coords)
    fixed_ids, moving_ids, epi_local, valid, para_local, k = groups(coords, feats)
    table = torch.as_tensor(rdkit_vdws, device=coords.device, dtype=torch.float32)
    element = feats["ref_element"].argmax(-1)
    if (element == 0).any():
        raise ValueError(
            "epitope guidance expects heavy-atom input with known elements; an atom with element index 0 (unknown or placeholder) was found."
        )
    fixed = coords[:, fixed_ids].float()
    return dict(
        fixed_ids=fixed_ids,
        moving_ids=moving_ids,
        epi_local=epi_local,
        valid=valid,
        para_local=para_local,
        k=k,
        fixed=fixed,
        moving=coords[:, moving_ids].float(),
        ra=table[element[moving_ids]],
        rb=table[element[fixed_ids]],
    )


def _term(setup, accelerated):
    return rigid_core.GroupMinTerm(
        setup["fixed"], setup["epi_local"], setup["para_local"], setup["k"], accelerated
    )


@_traced
@rigid_core.tf32_off()
@torch.no_grad()
def refine_epitope(coords, feats, iterations=40, core="auto"):
    """Rigid refinement of the antibody group towards the epitope; ``core``
    (sample_diffusion.guidance.rigid.core) selects the implementation."""
    if coords.ndim != 3:
        raise ValueError("epitope guidance requires [sample, atom, xyz].")
    setup = _setup(coords, feats)
    k, n = setup["k"], setup["epi_local"].shape[0]

    def run(accelerated):
        term = _term(setup, accelerated)
        new, accepted, info = rigid_core.refine(
            setup["moving"],
            setup["ra"],
            setup["fixed"],
            setup["rb"],
            term,
            iterations=iterations,
            accelerated=accelerated,
        )
        result = coords.clone()
        result[:, setup["moving_ids"]] = new.to(coords.dtype)
        first_d = info["aux_first"]
        # the status is read off the coordinates that are returned
        final_d, _, _ = term.distances(result[:, setup["moving_ids"]].float())
        logger.info(
            "EPITOPE_GUIDANCE refine K=%d n=%d reached_before=%s reached_after=%s energy %s -> %s status=%s accepted=%s",
            k,
            n,
            reached_count(first_d).tolist(),
            reached_count(final_d).tolist(),
            info["first_energy"].tolist(),
            info["final_energy"].tolist(),
            _status(
                reached_count(first_d) >= k, reached_count(final_d) >= k, accepted > 0
            ),
            accepted.tolist(),
        )
        return result

    return rigid_core.dispatch("EPITOPE_GUIDANCE", "refine", run, coords, core)


def _interface_patch(moving, fixed, accelerated):
    """The antibody atoms that face the antigen in the current pose: per sample, the `n`
    moving atoms closest to any fixed atom (n = max(PATCH_MINIMUM, PATCH_FRACTION *
    atoms), the same for every sample). With the paratope defined as the whole antibody
    this is what defines the binding face and the tip; it needs no numbering scheme.
    Returns [S, n, 3]."""
    s_, m_ = moving.shape[0], moving.shape[1]
    n = min(m_, max(PATCH_MINIMUM, int(math.ceil(PATCH_FRACTION * m_))))
    if accelerated:
        from opendde.tfg.group_contact import nearest_fixed_distance

        nearest = nearest_fixed_distance(moving, fixed)  # [S, M]
    else:
        nearest = torch.stack(
            [
                torch.cdist(
                    moving[i], fixed[i], compute_mode="donot_use_mm_for_euclid_dist"
                )
                .min(-1)
                .values
                for i in range(s_)
            ]
        )
    return torch.stack(
        [moving[i, torch.topk(-nearest[i], n, dim=-1).indices] for i in range(s_)]
    )


def _candidates(coords, feats, setup, accelerated):
    """The candidate poses of the coarse search and a note on the approach axes.

    Each candidate turns the binding face of the moving group (the direction from the
    group centre to the paratope centre) towards the epitope, spins it about the
    approach axis and places the paratope TIP (the mean of the TIP_FRACTION of paratope
    atoms that reach furthest along the binding-face direction, a point on the antibody
    surface) at STANDOFFS from the epitope centre along that axis. The paratope centre
    itself is not used as the anchor: for a paratope spread over both chains it lies
    inside the antibody, and a placement 2 to 12 A from the epitope would bury the whole
    antibody in the antigen. Candidate p = (axis * SPINS + spin) * len(STANDOFFS) +
    standoff; place(p) builds it for every sample and transforms() gives all of them as
    (R, t) for the accelerated search."""
    fixed, moving = setup["fixed"], setup["moving"]
    epi_local, valid, para_local = (
        setup["epi_local"],
        setup["valid"],
        setup["para_local"],
    )
    samples = coords.shape[0]
    s_, n_, m_ = samples, epi_local.shape[0], epi_local.shape[1]
    fixed_epi = fixed[:, epi_local.clamp_min(0).reshape(-1)].reshape(s_, n_, m_, 3)
    resid_centres = (fixed_epi * valid[None, :, :, None]).sum(2) / valid.sum(1)[
        None, :, None
    ].clamp_min(1)
    centroid = resid_centres.mean(1)
    # whole-antibody mode (paratope = every movable atom): the binding face comes from
    # the pose itself
    auto_face = int(para_local.numel()) == int(moving.shape[1])
    para_pos = (
        _interface_patch(moving, fixed, accelerated)
        if auto_face
        else moving[:, para_local]
    )
    face = para_pos.mean(1) - moving.mean(1)
    face = face / torch.linalg.vector_norm(face, dim=-1, keepdim=True).clamp_min(1e-6)
    reach = (para_pos * face[:, None]).sum(-1)  # [S, P] extent along the face direction
    n_tip = max(1, int(math.ceil(TIP_FRACTION * para_pos.shape[1])))
    tip_idx = torch.topk(reach, n_tip, dim=-1).indices
    tip = torch.gather(para_pos, 1, tip_idx[..., None].expand(-1, -1, 3)).mean(1)
    asym = feats["asym_id"][feats["atom_to_token_idx"]].to(coords.device)
    axes, note = approach_axes(
        fixed, asym[setup["fixed_ids"]], epi_local, valid, centroid
    )
    aligns = [_rotation_aligning(face, -u) for u in axes]
    n_spin, n_stand = SPINS, len(STANDOFFS)
    cache = {}

    def place(p):
        a, rem = divmod(p, n_spin * n_stand)
        i, r = divmod(rem, n_stand)
        u = axes[a]
        if a not in cache:
            cache.clear()
            cache[a] = torch.bmm(moving - tip[:, None], aligns[a].transpose(1, 2))
        spin = _rotation_about(u, 2.0 * math.pi * i / n_spin)
        rotated = torch.bmm(cache[a], spin.transpose(1, 2))
        return rotated + (centroid + STANDOFFS[r] * u)[:, None]

    def transforms():
        angles = torch.tensor(
            [2.0 * math.pi * i / n_spin for i in range(n_spin)],
            device=coords.device,
            dtype=torch.float64,
        )
        stand = torch.tensor(STANDOFFS, device=coords.device, dtype=torch.float32)
        Rs, ts = [], []
        for u, align in zip(axes, aligns):
            spins = _rotation_about(
                u[:, None].expand(-1, n_spin, -1).reshape(-1, 3),
                angles.repeat(samples),
            ).view(samples, n_spin, 3, 3)
            Rm = torch.matmul(spins, align[:, None])  # [S,spin,3,3]
            shift = torch.matmul(tip[:, None, None, :], Rm.transpose(-1, -2))[:, :, 0]
            tt = (centroid[:, None, :] + stand[None, :, None] * u[:, None, :])[
                :, None, :, :
            ] - shift[:, :, None, :]  # [S,spin,stand,3]
            Rs.append(Rm[:, :, None].expand(-1, -1, n_stand, -1, -1))
            ts.append(tt)
        R = torch.cat(Rs, 1).reshape(samples, -1, 3, 3).contiguous()
        t = torch.cat(ts, 1).reshape(samples, -1, 3).contiguous()
        return R, t

    return place, transforms, len(axes) * n_spin * n_stand, note


@_traced
@rigid_core.tf32_off()
@torch.no_grad()
def search_epitope(coords, feats, core="auto"):
    """Coarse pose search from the epitope geometry alone (no crystal pose, no pairing):
    the candidates of ``_candidates``; one with a severe clash is dropped, and the best
    remaining one replaces the current pose only if it has a lower energy. A sample that
    already meets the request is not moved; ``core`` selects the implementation."""
    setup = _setup(coords, feats)
    k, n = setup["k"], setup["epi_local"].shape[0]
    d0, _, _ = _term(setup, False).distances(setup["moving"])
    entry_ok = reached_count(d0) >= k
    if bool(entry_ok.all()):
        logger.info(
            "EPITOPE_GUIDANCE coarse skipped: every sample already meets the request K=%d n=%d reached=%s",
            k,
            n,
            reached_count(d0).tolist(),
        )
        return coords

    def run(accelerated):
        term = _term(setup, accelerated)
        place, transforms, n_candidates, note = _candidates(
            coords, feats, setup, accelerated
        )
        out = rigid_core.search(
            setup["moving"],
            setup["ra"],
            setup["fixed"],
            setup["rb"],
            term,
            place,
            n_candidates,
            entry_ok,
            transforms=transforms,
            accelerated=accelerated,
        )
        best = out["best"]
        chosen = setup["moving"].clone()
        for p in sorted(set(best[best >= 0].tolist())):
            chosen = torch.where((best == p)[:, None, None], place(p), chosen)
        result = coords.clone()
        result[:, setup["moving_ids"]] = chosen.to(coords.dtype)
        d1, _, _ = term.distances(result[:, setup["moving_ids"]].float())
        logger.info(
            "EPITOPE_GUIDANCE coarse axes=%s candidates=%d K=%d n=%d reached_before=%s reached_after=%s energy_before=%s energy_after=%s skipped_already_satisfied=%s %s",
            note,
            n_candidates,
            k,
            n,
            reached_count(d0).tolist(),
            reached_count(d1).tolist(),
            out["entry_energy"].tolist(),
            out["best_energy"].tolist(),
            entry_ok.tolist(),
            out["stats"],
        )
        return result

    return rigid_core.dispatch("EPITOPE_GUIDANCE", "search", run, coords, core)
