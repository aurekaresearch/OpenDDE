import numpy as np
import pytest
import torch
from biotite.structure import AtomArray

from opendde.config.inference import build_inference_config
from opendde.data.inference import json_to_feature
from runner.inference import inference_model_state

MAX_DISTANCE_ANGSTROM = 32.0


def _sample(monkeypatch, spec):
    monkeypatch.setattr(
        json_to_feature,
        "add_entity_atom_array",
        lambda sample: {"sequences": sample["sequences"]},
    )
    return json_to_feature.SampleDictToFeatures(
        {"sequences": [], "distance_constraint": spec}
    )


def _complex():
    """Entity 1: three residues, entity 2: two residues, two atoms per residue."""
    entity = [1] * 6 + [2] * 4
    res_id = [1, 1, 2, 2, 3, 3, 1, 1, 2, 2]
    atoms = AtomArray(len(entity))
    atoms.set_annotation("label_entity_id", np.array([str(e) for e in entity]))
    atoms.set_annotation("copy_id", np.ones(len(entity), dtype=int))
    atoms.set_annotation("res_id", np.array(res_id))
    atom_to_token_idx = torch.arange(len(entity)) // 2
    return atoms, atom_to_token_idx, 5


def test_site_constraint_marks_nearest_source_condition(monkeypatch):
    spec = {
        "site": [
            {
                "source": [{"entity": 2}],
                "site": [{"entity": 1, "positions": [2, 3]}],
                "max_distance": 10.0,
            }
        ]
    }
    feature = _sample(monkeypatch, spec).build_distance_constraint_feature(*_complex())

    assert feature.shape == (5, 5, 5)
    site_present = feature[..., 3].nonzero().tolist()
    assert site_present == [[3, 1], [3, 2], [4, 1], [4, 2]]
    assert torch.all(feature[3, 1, 4] == 10.0 / MAX_DISTANCE_ANGSTROM)
    assert feature[..., 0].sum() == 0


def test_pair_constraint_is_symmetric_with_default_minimum(monkeypatch):
    spec = {
        "pair": [
            {
                "left": [{"entity": 1, "copy": 1, "positions": [1]}],
                "right": [{"entity": 2, "positions": [2]}],
                "max_distance": 8.0,
            }
        ]
    }
    feature = _sample(monkeypatch, spec).build_distance_constraint_feature(*_complex())

    assert feature[..., 0].nonzero().tolist() == [[0, 4], [4, 0]]
    assert torch.all(feature[0, 4, :3] == torch.tensor([1.0, 0.0, 0.25]))
    assert torch.equal(feature[0, 4], feature[4, 0])


def test_selector_that_matches_nothing_is_an_error(monkeypatch):
    spec = {
        "site": [
            {
                "source": [{"entity": 2}],
                "site": [{"entity": 1, "positions": [99]}],
                "max_distance": 10.0,
            }
        ]
    }
    with pytest.raises(ValueError, match="matches no residue"):
        _sample(monkeypatch, spec).build_distance_constraint_feature(*_complex())


def test_unknown_distance_constraint_key_is_an_error(monkeypatch):
    with pytest.raises(ValueError, match="pair and/or site"):
        _sample(monkeypatch, {"pocket": []}).build_distance_constraint_feature(
            *_complex()
        )


def test_only_opendde_v2_builds_the_constraint_embedder():
    v1 = build_inference_config(model_name="opendde_v1", fill_required_with_null=True)
    v2 = build_inference_config(model_name="opendde_v2", fill_required_with_null=True)

    assert v1.get("constraint_embedder") is False
    assert v2.get("constraint_embedder") is True


def test_inference_state_keeps_the_embedder_weights_the_model_builds():
    weights = torch.ones(1)
    checkpoint = {
        "model": {
            "trunk.w": weights,
            "constraint_embedder.w": weights,
        }
    }

    assert set(inference_model_state(checkpoint)) == {"trunk.w"}
    kept = inference_model_state(checkpoint, keep=["constraint_embedder"])
    assert set(kept) == {"trunk.w", "constraint_embedder.w"}
