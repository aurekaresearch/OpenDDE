"""The rigid-body guidance of one input: whether it applies, to which request, and when.

RigidPlan.build decides once per input, from its features and the guidance config,
whether rigid-body guidance is "on", "control" (the atom-level contact restraint is
dropped but nothing moves) or "off", and whether it serves an epitope request
(epitope_guidance) or contact pairs (rigid_contact). The sampler then calls

    early(x0, step_i)  on the denoiser's clean estimate x0 at intermediate steps. There
        the noisy state is a cloud of tens of Angstrom on which the request is trivially
        met, but x0 is a compact structure on which it is meaningful. The moving group
        of x0 is moved rigidly (refinement, a coarse search for the samples that still
        miss the request, a second refinement) and the sampler's update uses the guided
        x0, so the trajectory is pulled towards a pose that meets the request while the
        network can still adapt the interface in the remaining steps.
    late(x, step_i)    on the sampled state: coarse searches and refinements at the
        last steps.

rigid.early_pass and rigid.late_pass turn either off.
"""

from dataclasses import dataclass
from typing import Any

import torch

from opendde.tfg import epitope_guidance, rigid_contact
from opendde.tfg.config import RigidConfig, TFGConfig
from opendde.utils.logger import get_logger

logger = get_logger(__name__)


def rigid_mode(feats, tfg_enabled=True, contact="auto"):
    """The rigid-body mode in force for this input: "on", "off" or "control".

    ``contact`` is sample_diffusion.guidance.rigid.contact. "auto" (the default): "on"
    when TFG is enabled and the input carries an epitope request, or contact pairs that
    rigid guidance can apply (``movable_chains`` is given, or the complex has exactly
    two chains); "off" otherwise, so a contact request on any other complex keeps the
    atom-level restraint and an input without a constraint is not touched. "on", "off"
    and "control" are taken as given.
    """
    if contact != "auto":
        return contact
    if not tfg_enabled:
        return "off"
    if epitope_guidance.active(feats):
        return "on"
    pairs = feats.get("user_distance_restraint_index")
    if pairs is None or pairs.numel() == 0:
        return "off"
    movable = feats.get("user_rigid_movable_atom")
    if movable is not None and movable.numel() != 0:
        return "on"
    chains = feats["asym_id"][feats["atom_to_token_idx"]]
    return "on" if torch.unique(chains).numel() == 2 else "off"


def x0_step_active(step_i, rigid):
    """Whether the early pass (``rigid``: the RigidConfig) runs at this step."""
    return (
        rigid.early_pass
        and rigid.early_start <= step_i <= rigid.early_last
        and (step_i - rigid.early_start) % rigid.early_every == 0
    )


@dataclass
class RigidPlan:
    feats: dict[str, Any]
    mode: str
    epitope: bool
    rigid: RigidConfig
    coarse_steps: tuple[int, ...]
    refine_steps: tuple[int, ...]
    last_step: int
    early_calls: int = 0

    @classmethod
    def build(cls, feats, tfg_cfg: TFGConfig, n_atom, num_steps):
        """The plan of one input. A request that cannot be applied fails here rather
        than at its first guided step."""
        rigid = tfg_cfg.rigid
        mode = rigid_mode(feats, tfg_cfg.enable, rigid.contact)
        epitope = epitope_guidance.active(feats)
        if mode != "on" and epitope:
            raise ValueError(
                "constraint.epitope is applied only by rigid-body guidance; do not set "
                "sample_diffusion.guidance.rigid.contact to off or control, or remove "
                "constraint.epitope."
            )
        if mode != "off" and not tfg_cfg.enable:
            raise ValueError("Rigid-body guidance requires TFG to be enabled")
        if mode == "on":
            if not epitope and feats["user_distance_restraint_index"].numel() == 0:
                raise ValueError(
                    "sample_diffusion.guidance.rigid.contact=on needs either contact "
                    "pairs or an epitope request; there is nothing to apply."
                )
            probe = torch.empty(1, n_atom, 3)
            if epitope:
                epitope_guidance.groups(probe, feats)
            else:
                rigid_contact.contact_groups(probe, feats)
        coarse, refine = (
            rigid_contact.intervention_schedule(
                num_steps, rigid.late_start, rigid.late_every
            )
            if mode == "on" and rigid.late_pass
            else ((), ())
        )
        return cls(
            feats, mode, epitope, rigid, tuple(coarse), tuple(refine), num_steps - 1
        )

    def _moves(self):
        if self.epitope:
            return epitope_guidance.refine_epitope, epitope_guidance.search_epitope
        return rigid_contact.refine_rigid_contact, rigid_contact.search_rigid_contact

    def early(self, x0, step_i):
        """The early pass on the clean estimate x0 [sample, atom, xyz]; x0 itself when
        it is not scheduled at this step. Smallest move first: a sample that misses the
        request by little is nudged, not re-docked, and only the samples that still
        miss it get the coarse search."""
        if self.mode != "on" or not x0_step_active(step_i, self.rigid):
            return x0
        if x0.ndim != 3:
            raise ValueError("rigid guidance of x0 expects [sample, atom, xyz]")
        refine, search = self._moves()
        core = self.rigid.core
        y = refine(x0.float(), self.feats, iterations=40, core=core)
        y = search(y, self.feats, core=core)
        y = refine(y, self.feats, iterations=40, core=core)
        self.early_calls += 1
        logger.info(
            "%s x0 hook step=%d call=%d",
            "EPITOPE_GUIDANCE" if self.epitope else "RIGID_CONTACT",
            step_i,
            self.early_calls,
        )
        return y.to(x0.dtype)

    def late(self, x, step_i):
        """The late pass on the sampled state: coarse search at the coarse steps,
        refinement (120 iterations at the last step, 40 before) at the refine steps."""
        refine, search = self._moves()
        if step_i in self.coarse_steps:
            x = search(x, self.feats, core=self.rigid.core)
        if step_i in self.refine_steps:
            iterations = 120 if step_i == self.last_step else 40
            x = refine(x, self.feats, iterations=iterations, core=self.rigid.core)
        return x
