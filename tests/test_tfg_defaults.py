"""The defaults of the rigid-body guidance are the evaluated settings, and they resolve per input and per machine."""

import logging

import pytest
import torch

from opendde.tfg import rigid_contact as rc
from opendde.tfg import rigid_core, rigid_plan
from opendde.tfg.config import RigidConfig, parse_tfg_config


def contact_feats(chains, movable=None):
    """Two contact pairs between chain 0 and the last chain; one atom per token."""
    atoms = len(chains)
    feats = {
        "asym_id": torch.tensor(chains),
        "atom_to_token_idx": torch.arange(atoms),
        "user_distance_restraint_index": torch.tensor([[0, 0], [atoms - 1, atoms - 2]]),
    }
    if movable is not None:
        feats["user_rigid_movable_atom"] = torch.tensor(movable)
    return feats


def test_the_early_pass_defaults_to_the_evaluated_schedule():
    steps = [s for s in range(200) if rigid_plan.x0_step_active(s, RigidConfig())]
    assert steps == list(range(100, 188, 3)) and len(steps) == 30


def test_the_early_pass_can_be_turned_off():
    rigid = RigidConfig(early_pass=False)
    assert not [s for s in range(200) if rigid_plan.x0_step_active(s, rigid)]


def test_the_late_pass_defaults_to_the_evaluated_schedule():
    rigid = RigidConfig()
    coarse, refine = rc.intervention_schedule(200, rigid.late_start, rigid.late_every)
    assert coarse == [190, 199]
    assert refine == [190, 192, 194, 196, 198, 199]


def test_the_default_late_pass_fits_a_short_run():
    coarse, refine = rc.intervention_schedule(100, RigidConfig().late_start)
    assert coarse == [99] and refine == [99]


def test_the_guidance_config_carries_the_rigid_settings():
    assert parse_tfg_config(None).rigid == RigidConfig()
    rigid = parse_tfg_config({"rigid": {"contact": "off", "late_start": 150}}).rigid
    assert rigid == RigidConfig(contact="off", late_start=150)


@pytest.mark.parametrize(
    "fields",
    [
        {"contact": "maybe"},
        {"core": "maybe"},
        {"early_every": 0},
        {"early_start": 120, "early_last": 110},
        {"late_every": 0},
        {"late_start": -1},
    ],
)
def test_invalid_rigid_settings_are_refused(fields):
    with pytest.raises(ValueError, match="rigid"):
        RigidConfig(**fields)


def test_rigid_guidance_is_chosen_from_the_input():
    epitope = {"user_epitope_atom_index": torch.zeros(1, 1, dtype=torch.long)}
    assert rigid_plan.rigid_mode(epitope) == "on"
    assert (
        rigid_plan.rigid_mode(contact_feats([0, 0, 1, 1], [False, False, True, True]))
        == "on"
    )
    assert (
        rigid_plan.rigid_mode(contact_feats([0, 0, 1, 1])) == "on"
    )  # exactly two chains
    assert (
        rigid_plan.rigid_mode(contact_feats([0, 1, 2, 2])) == "off"
    )  # no movable_chains, three chains
    assert rigid_plan.rigid_mode({}) == "off"  # no constraint
    assert rigid_plan.rigid_mode(epitope, tfg_enabled=False) == "off"


@pytest.mark.parametrize("value", ["off", "control", "on"])
def test_an_explicit_rigid_mode_is_taken_as_given(value):
    assert rigid_plan.rigid_mode({}, contact=value) == value


def test_the_default_core_falls_back_quietly_on_cpu(caplog):
    caplog.set_level(logging.DEBUG)
    out = rigid_core.dispatch(
        "RIGID_CONTACT",
        "refine",
        lambda accelerated: accelerated,
        torch.zeros(1),
        "auto",
    )
    assert out is False
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_command_line_overrides_become_rigid_settings():
    from opendde.tfg.config import parse_rigid_overrides

    overrides = parse_rigid_overrides(
        ["contact=off", "late_pass=false", "late_start=150"]
    )
    assert RigidConfig(**overrides) == RigidConfig(
        contact="off", late_pass=False, late_start=150
    )
    for bad in ("contact", "speed=3", "late_pass=no"):
        with pytest.raises(ValueError, match="rigid override"):
            parse_rigid_overrides([bad])
