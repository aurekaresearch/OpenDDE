"""Clash terms of rigid-body guidance in plain torch, on any device.

For moving poses against a fixed cloud: the soft-overlap energy sum relu(0.85 (ra + rb)
- d)^2 (accumulated in float64), the deepest severe overlap max relu(0.75 (ra + rb) - d),
the gradient of 0.5 * 20 * energy, and, given a reference pose, whether a pair is severe
that was not severe at the reference pose.

Only pairs closer than the overlap cutoff contribute, so the fixed cloud is bucketed
into a uniform grid with cells at least that wide. A moving atom whose 27 surrounding
cells are empty touches nothing and is dropped at once; the pairs of the others are
listed exactly, without padding. Distances use the arithmetic of torch.cdist
(compute_mode="donot_use_mm_for_euclid_dist"): squares added as (dx^2 + dz^2) + dy^2.
clash_field.ClashField computes the same terms with a Triton kernel.
"""

import torch
import torch.nn.functional as F

SOFT = 0.85
HARD = 0.75
MAX_CELLS = 2**24
_OFFSETS = torch.tensor(
    [(i // 9 - 1, (i // 3) % 3 - 1, i % 3 - 1) for i in range(27)], dtype=torch.long
)


def skew_matrix(w):
    z = torch.zeros_like(w[..., 0])
    return torch.stack(
        [
            torch.stack([z, -w[..., 2], w[..., 1]], -1),
            torch.stack([w[..., 2], z, -w[..., 0]], -1),
            torch.stack([-w[..., 1], w[..., 0], z], -1),
        ],
        -2,
    )


def build_cells(B, rb, h):
    """Uniform grid of the fixed cloud B [S,N,3]: its points sorted by cell, and the first
    point and point count of every cell (cells of sample s start at coff[s])."""
    S, N, _ = B.shape
    while True:
        lo = B.min(1).values - 0.5 * h
        hi = B.max(1).values + 0.5 * h
        dims = torch.ceil((hi - lo) / h).long() + 1
        ncell_s = dims.prod(1)
        if int(ncell_s.max()) <= MAX_CELLS:
            break
        h *= 2.0
    c = torch.floor((B - lo[:, None]) / h).long()
    c = torch.minimum(torch.clamp_min(c, 0), dims[:, None] - 1)
    coff = torch.cumsum(ncell_s, 0) - ncell_s
    cid = (
        (c[..., 0] * dims[:, None, 1] + c[..., 1]) * dims[:, None, 2]
        + c[..., 2]
        + coff[:, None]
    )
    flat = cid.flatten()
    order = torch.argsort(flat, stable=True)
    ntot = int(ncell_s.sum())
    cnt = torch.bincount(flat, minlength=ntot).to(torch.int32)
    start = torch.cumsum(cnt, 0, dtype=torch.int32) - cnt
    return dict(
        Bs=B.reshape(-1, 3)[order].contiguous(),
        rbs=rb.repeat(S)[order].contiguous(),
        start=start.contiguous(),
        cnt=cnt.contiguous(),
        lo=lo.contiguous().float(),
        dims=dims.to(torch.int32).contiguous(),
        coff=coff.to(torch.int64).contiguous(),
        h=h,
    )


def cdist_distance(x, b):
    """|x - b| with torch.cdist's (donot_use_mm) order of operations."""
    diff = x - b
    sq = diff * diff
    return torch.sqrt((sq[..., 0] + sq[..., 2]) + sq[..., 1])


class GridClashField:
    """Clash terms against the fixed cloud B [S,N,3] (radii rb [N]) of moving clouds with
    radii ra [M]; the grid is built once."""

    def __init__(self, B, rb, ra):
        self.S, self.N, _ = B.shape
        self.M = ra.shape[0]
        self.dev = B.device
        self.ra = ra.float()
        cutoff = SOFT * float(ra.max() + rb.max())
        self.cells = build_cells(B.float(), rb.float(), 1.02 * cutoff + 1e-3)
        self.h = self.cells["h"]
        dims = self.cells["dims"].long()
        self._dims = dims
        # near[s, x + 1, y + 1, z + 1]: some fixed point lies in the 27 cells around cell
        # (x, y, z) of sample s, for x in -1..dims (cells outside -1..dims touch nothing)
        size = (dims.max(0).values + 2).tolist()
        occupied = torch.zeros(self.S, *size, dtype=torch.float32, device=self.dev)
        for s in range(self.S):
            dx, dy, dz = dims[s].tolist()
            off = int(self.cells["coff"][s])
            occupied[s, 1 : dx + 1, 1 : dy + 1, 1 : dz + 1] = (
                self.cells["cnt"][off : off + dx * dy * dz].view(dx, dy, dz) > 0
            ).float()
        self._near = F.max_pool3d(occupied[:, None], 3, stride=1, padding=1)[:, 0] > 0

    def pairs(self, X, inst):
        """The (atom, fixed point) pairs closer than one cell: X [Q,M,3] poses of samples
        inst [Q]. Returns flat atom indices into X.view(-1, 3) and indices into the
        sorted fixed points."""
        c = self.cells
        Q, M = X.shape[0], X.shape[1]
        lo = c["lo"][inst][:, None]
        dims = self._dims[inst][:, None]
        cell = torch.floor((X - lo) / self.h).long()
        inside = ((cell >= -1) & (cell <= dims)).all(-1)
        cell = torch.minimum(torch.clamp_min(cell, -1), dims)
        s_of = inst[:, None].expand(Q, M)
        near = (
            inside
            & self._near[s_of, cell[..., 0] + 1, cell[..., 1] + 1, cell[..., 2] + 1]
        )
        atom = torch.nonzero(near.flatten()).flatten()
        if atom.numel() == 0:
            empty = torch.zeros(0, dtype=torch.long, device=self.dev)
            return empty, empty
        s_atom = s_of.flatten()[atom]
        neighbour = cell.view(-1, 3)[atom][:, None] + _OFFSETS.to(self.dev)  # [A,27,3]
        d_atom = dims.expand(Q, M, 3).reshape(-1, 3)[atom][:, None]
        valid = ((neighbour >= 0) & (neighbour < d_atom)).all(-1)
        cid = (
            (neighbour[..., 0] * d_atom[..., 1] + neighbour[..., 1]) * d_atom[..., 2]
            + neighbour[..., 2]
            + c["coff"][s_atom][:, None]
        )
        cid = torch.where(valid, cid, torch.zeros_like(cid))
        count = torch.where(valid, c["cnt"][cid].long(), torch.zeros_like(cid))
        first = c["start"][cid].long()
        count = count.flatten()
        total = int(count.sum())
        slot = torch.repeat_interleave(
            torch.arange(count.numel(), device=self.dev), count
        )
        rank = (
            torch.arange(total, device=self.dev)
            - (torch.cumsum(count, 0) - count)[slot]
        )
        return atom[slot // 27], first.flatten()[slot] + rank

    def terms(self, X, inst, X_old=None, with_grad=False):
        """X [Q,M,3] poses of samples inst [Q]. Returns clash [Q] fp32 (sum overlap^2),
        depth [Q] fp32, new_severe [Q] bool (with X_old [S,M,3]: a pair severe at X but
        not at X_old of its sample), grad [Q,M,3] fp32 (with_grad)."""
        Q, M = X.shape[0], X.shape[1]
        X = X.float()
        atom, point = self.pairs(X, inst)
        item = atom // M
        x = X.reshape(-1, 3)[atom]
        b = self.cells["Bs"][point]
        rs = self.ra[atom % M] + self.cells["rbs"][point]
        d = cdist_distance(x, b).clamp_min(1e-6)
        overlap = torch.relu(SOFT * rs - d)
        clash = torch.zeros(Q, dtype=torch.float64, device=self.dev)
        clash.index_add_(0, item, overlap.double().square())
        depth = torch.zeros(Q, dtype=torch.float32, device=self.dev)
        depth.scatter_reduce_(0, item, torch.relu(HARD * rs - d), "amax")
        new = None
        if X_old is not None:
            x_old = X_old.float()[inst].reshape(-1, 3)[atom]
            fresh = (d < HARD * rs) & (
                cdist_distance(x_old, b).clamp_min(1e-6) >= HARD * rs
            )
            new = torch.zeros(Q, dtype=torch.long, device=self.dev)
            new = new.index_add_(0, item, fresh.long()) > 0
        grad = None
        if with_grad:
            coeff = torch.where(d > 1e-6, -20.0 * overlap / d, torch.zeros_like(d))
            total = torch.zeros(Q * M, dtype=torch.float32, device=self.dev)
            total.index_add_(0, atom, coeff)
            pull = torch.zeros(Q * M, 3, dtype=torch.float32, device=self.dev)
            pull.index_add_(0, atom, coeff[:, None] * b)
            grad = (total[:, None] * X.reshape(-1, 3) - pull).view(Q, M, 3)
        return clash.float(), depth, new, grad

    def run(self, X, X_old=None, with_grad=False):
        """clash_field.ClashField.run: X [S,K,M,3] -> clash [S,K], depth [S,K],
        new_severe [S,K] (with X_old [S,M,3]), grad [S,K,M,3] (with_grad)."""
        S, K = X.shape[0], X.shape[1]
        inst = torch.arange(S, device=self.dev).repeat_interleave(K)
        clash, depth, new, grad = self.terms(
            X.reshape(S * K, self.M, 3), inst, X_old, with_grad
        )
        return (
            clash.view(S, K),
            depth.view(S, K),
            None if new is None else new.view(S, K),
            None if grad is None else grad.view(S, K, self.M, 3),
        )


def cdist_order_matches(device="cuda", n=2000):
    """True iff torch.cdist(donot_use_mm) on this torch/CUDA build equals sqrt((dx^2 +
    dz^2) + dy^2) with separately rounded fp32 squares, the order the kernels reproduce.
    When it is False the kernels' per-pair distances can differ from cdist by one fp32
    ulp, and guidance uses the torch implementation instead."""
    g = torch.Generator(device="cpu").manual_seed(0)
    X = (torch.rand(n, 3, generator=g) * 50).to(device)
    B = (torch.rand(n, 3, generator=g) * 50).to(device)
    d_ref = torch.cdist(X, B, compute_mode="donot_use_mm_for_euclid_dist")
    diff = X[:, None, :] - B[None, :, :]
    sq = diff * diff
    d = torch.sqrt((sq[..., 0] + sq[..., 2]) + sq[..., 1])
    return bool(torch.equal(d, d_ref))
