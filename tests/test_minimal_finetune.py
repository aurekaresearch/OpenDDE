# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from biotite.structure import AtomArray

from opendde.config.inference import build_inference_config
from opendde.data.utils import data_type_transform, make_dummy_feature
from opendde.model.generator import TrainingNoiseSampler
from opendde.model.opendde import OpenDDE
from opendde.utils.checkpoint import load_checkpoint_file
from runner import finetune as finetune_mod
from runner.finetune import (
    _parse_cif_to_sample,
    _validate_cif_polymer_metadata,
    configure_trainable_parameters,
    diffusion_mse_loss,
    discover_structures,
    distogram_loss,
    finetune_step,
    save_checkpoint,
)
from runner.inference import inference_model_state


def test_discover_structures_sorts_and_filters(tmp_path):
    (tmp_path / "b.pdb").write_text("", encoding="utf-8")
    (tmp_path / "a.cif").write_text("", encoding="utf-8")
    sub = tmp_path / "nested"
    sub.mkdir()
    (sub / "c.cif.gz").write_bytes(b"")
    (tmp_path / "ignore.json").write_text("[]", encoding="utf-8")

    found = discover_structures(tmp_path)
    assert [path.name for path in found] == ["a.cif", "b.pdb", "c.cif.gz"]
    assert discover_structures(tmp_path / "a.cif") == [tmp_path / "a.cif"]

    with pytest.raises(FileNotFoundError):
        discover_structures(tmp_path / "missing")
    with pytest.raises(ValueError, match="must be a .cif"):
        discover_structures(tmp_path / "ignore.json")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No .cif"):
        discover_structures(empty)


def test_parse_cif_rejects_polymer_without_entity_poly_metadata(monkeypatch):
    atoms = AtomArray(4)
    atoms.coord = np.zeros((4, 3), dtype=np.float32)
    atoms.chain_id = np.array(["A", "A", "B", "B"])
    atoms.res_id = np.array([1, 2, 1, 2])
    atoms.res_name = np.array(["ALA", "GLY", "ALA", "GLY"])
    atoms.element = np.array(["C", "C", "C", "C"])
    atoms.set_annotation("label_entity_id", np.array(["1", "1", "2", "2"]))

    class _PartialEntityPolyParser:
        methods: list[str] = []
        # Chain A declared, Chain B (2-residue polymer) missing from _entity_poly.
        entity_poly_type: dict[str, str] = {"1": "polypeptide(L)"}

        def __init__(self, _path: str) -> None:
            pass

        def get_structure(self, **_kwargs):
            return atoms.copy()

        @staticmethod
        def get_poly_res_names(_arr):
            return {"1": np.array(["ALA", "GLY"])}

        @staticmethod
        def mse_to_met(arr):
            return arr

        @staticmethod
        def fix_arginine(arr):
            return arr

    monkeypatch.setattr(finetune_mod, "MMCIFParser", _PartialEntityPolyParser)
    with pytest.raises(ValueError, match="_entity_poly"):
        _parse_cif_to_sample("custom.cif", "custom")

    class _EmptyEntityPolySeqParser(_PartialEntityPolyParser):
        entity_poly_type = {"1": "polypeptide(L)", "2": "polypeptide(L)"}

        @staticmethod
        def get_poly_res_names(_arr):
            # Real MMCIFParser returns an empty array when _entity_poly_seq
            # exists but has no rows for entity "2".
            return {"1": np.array(["ALA", "GLY"]), "2": np.array([], dtype=str)}

    monkeypatch.setattr(finetune_mod, "MMCIFParser", _EmptyEntityPolySeqParser)
    with pytest.raises(ValueError, match="_entity_poly_seq"):
        _parse_cif_to_sample("custom.cif", "custom")


def test_validate_cif_polymer_metadata_allows_free_single_residue_ligand():
    # Two copies of a free single-residue GLY ligand must not be rejected.
    atoms = AtomArray(4)
    atoms.chain_id = np.array(["A", "A", "B", "B"])
    atoms.res_id = np.array([1, 1, 1, 1])
    atoms.res_name = np.array(["GLY", "GLY", "GLY", "GLY"])
    atoms.set_annotation("label_entity_id", np.array(["1", "1", "1", "1"]))
    _validate_cif_polymer_metadata(atoms, {}, {}, "free_gly.cif")


def test_load_structure_sample_enforces_max_tokens(monkeypatch):
    monkeypatch.setattr(
        finetune_mod,
        "_parse_cif_to_sample",
        lambda *_args, **_kwargs: {"name": "big", "N_token": 50},
    )
    assert finetune_mod.load_structure_sample("big.cif", max_tokens=50)["N_token"] == 50
    with pytest.raises(ValueError, match="max_tokens=32"):
        finetune_mod.load_structure_sample("big.cif", max_tokens=32)


def test_sample_structure_skips_oversized_entries_and_errors_when_none_left(
    monkeypatch,
):
    import random
    from pathlib import Path

    sizes = {"big.cif": 100, "ok.cif": 12}

    def _fake_load(path, **_kwargs):
        n_tok = sizes[Path(path).name]
        if n_tok > 32:
            raise ValueError("exceeds max_tokens")
        return {"name": Path(path).stem, "N_token": n_tok}

    monkeypatch.setattr(finetune_mod, "load_structure_sample", _fake_load)
    active = [Path("big.cif"), Path("ok.cif")]
    sample = finetune_mod._sample_structure(active, random.Random(0), max_tokens=32)
    assert sample["name"] == "ok"
    assert Path("ok.cif") in active

    all_bad = [Path("big.cif")]
    with pytest.raises(RuntimeError, match="No valid structures remain"):
        finetune_mod._sample_structure(all_bad, random.Random(0), max_tokens=32)


def test_diffusion_mse_loss_is_rigid_invariant_and_masked():
    coords = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [1.5, 2.0, 0.0],
            [0.0, 2.0, 1.0],
            [99.0, -50.0, 25.0],  # unresolved atom
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor([1, 1, 1, 1, 0], dtype=torch.long)
    # 90-degree rotation about Z plus translation.
    rot = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32
    )
    shift = torch.tensor([5.0, -3.0, 2.0], dtype=torch.float32)
    transformed = coords @ rot.T + shift
    transformed[-1] = torch.tensor([-999.0, 888.0, -777.0])

    x_pred = transformed.unsqueeze(0).clone().requires_grad_(True)
    sigma = torch.tensor([16.0], dtype=torch.float32)
    zero_loss = diffusion_mse_loss(x_pred, coords, mask, sigma, sigma_data=16.0)
    assert float(zero_loss.item()) < 1e-6

    perturbed = transformed.unsqueeze(0).clone()
    perturbed[0, 0, 0] += 1.0
    perturbed.requires_grad_(True)
    loss = diffusion_mse_loss(perturbed, coords, mask, sigma, sigma_data=16.0)
    assert float(loss.item()) > 0.0
    loss.backward()
    assert perturbed.grad is not None
    assert torch.isfinite(perturbed.grad).all()
    assert torch.all(perturbed.grad[0, -1] == 0.0)
    assert torch.any(perturbed.grad[0, :4] != 0.0)

    # EDM noise weight (sigma^2 + sigma_data^2) / (sigma * sigma_data)^2:
    # at sigma=16 -> 2/256; at sigma=8 -> 5/256 (ratio = 2.5).
    loss_low_sigma = diffusion_mse_loss(
        perturbed.detach(), coords, mask, torch.tensor([8.0]), sigma_data=16.0
    )
    assert pytest.approx(float(loss_low_sigma.item()), rel=1e-5) == 2.5 * float(
        loss.item()
    )


def test_distogram_loss_assigns_bins_and_masks_unresolved():
    # Two resolved tokens at distance 5.0, one unresolved token.
    coords = torch.tensor(
        [[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [100.0, 0.0, 0.0]],
        dtype=torch.float32,
    )
    coord_mask = torch.tensor([1, 1, 0], dtype=torch.long)
    rep_mask = torch.tensor([1, 1, 1], dtype=torch.long)
    # 4 bins with breaks [2.0, 6.0, 10.0]:
    # distance 0.0 -> bin 0, distance 5.0 -> bin 1.
    logits = torch.zeros((3, 3, 4), dtype=torch.float32)
    logits[0, 0, 0] = 20.0
    logits[1, 1, 0] = 20.0
    logits[0, 1, 1] = 20.0
    logits[1, 0, 1] = 20.0
    # Deliberately wrong logits on masked row/column must not affect loss.
    logits[2, :, 3] = 50.0
    logits[:, 2, 3] = 50.0
    logits.requires_grad_(True)

    loss = distogram_loss(
        logits,
        coords,
        coord_mask,
        rep_mask,
        min_bin=2.0,
        max_bin=10.0,
        no_bins=4,
    )
    assert float(loss.item()) < 1e-6
    loss.backward()
    assert logits.grad is not None
    assert torch.all(logits.grad[2] == 0.0)
    assert torch.all(logits.grad[:, 2] == 0.0)


class _DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pairformer_stack = nn.Linear(4, 4)
        self.distogram_head = nn.Linear(4, 4)
        self.diffusion_module = nn.Linear(4, 4)
        self.diffusion_module.fixed_basis = nn.Parameter(
            torch.ones(4), requires_grad=False
        )
        self.confidence_head = nn.Linear(4, 4)
        self.constraint_embedder = nn.Linear(4, 4)


def test_configure_trainable_parameters_respects_scope_and_fixed_params():
    diffusion_only = _DummyModel()
    params = configure_trainable_parameters(diffusion_only, "diffusion")
    trainable_names = {
        name for name, param in diffusion_only.named_parameters() if param.requires_grad
    }
    assert trainable_names == {"diffusion_module.weight", "diffusion_module.bias"}
    assert len(params) == 2
    assert not diffusion_only.diffusion_module.fixed_basis.requires_grad
    assert diffusion_only.diffusion_module.training
    assert not diffusion_only.pairformer_stack.training
    assert not diffusion_only.confidence_head.training

    full_model = _DummyModel()
    configure_trainable_parameters(full_model, "all")
    trainable_names = {
        name for name, param in full_model.named_parameters() if param.requires_grad
    }
    assert trainable_names == {
        "pairformer_stack.weight",
        "pairformer_stack.bias",
        "distogram_head.weight",
        "distogram_head.bias",
        "diffusion_module.weight",
        "diffusion_module.bias",
    }
    assert not full_model.diffusion_module.fixed_basis.requires_grad
    assert full_model.pairformer_stack.training
    assert full_model.diffusion_module.training
    assert not full_model.confidence_head.training
    assert not full_model.constraint_embedder.training


def test_save_checkpoint_round_trips_with_inference_loader(tmp_path):
    model = _DummyModel()
    ckpt_path = save_checkpoint(model, tmp_path / "finetuned.pt")

    loaded = load_checkpoint_file(ckpt_path)
    state_v2 = inference_model_state(loaded, keep=["constraint_embedder"])
    assert set(state_v2) == set(model.state_dict())
    for key, expected in model.state_dict().items():
        torch.testing.assert_close(state_v2[key], expected)

    state_v1 = inference_model_state(loaded)
    assert all(not key.startswith("constraint_embedder.") for key in state_v1)


def test_get_pairformer_output_enable_grad_last_cycle_override():
    grad_flags: list[bool] = []
    pairformer = nn.Linear(4, 4, bias=False)

    def _pairformer_stack(s, z, **_kwargs):
        grad_flags.append(torch.is_grad_enabled())
        return pairformer(s), z

    stub = SimpleNamespace(
        configs=SimpleNamespace(
            triangle_multiplicative="torch", triangle_attention="torch"
        ),
        input_embedder=lambda feat, chunk_size=None: feat["x"],
        linear_no_bias_sinit=lambda x: x,
        linear_no_bias_zinit1=lambda x: x,
        linear_no_bias_zinit2=lambda x: x,
        relative_position_encoding=lambda relp: relp,
        linear_no_bias_token_bond=lambda tb: tb,
        layernorm_z_cycle=lambda z: z,
        linear_no_bias_z_cycle=lambda z: z,
        template_embedder=SimpleNamespace(n_blocks=0),
        msa_module=lambda feat, z, s_inputs, **_kwargs: z,
        layernorm_s=lambda s: s,
        linear_no_bias_s=lambda s: s,
        pairformer_stack=_pairformer_stack,
    )
    features = {
        "x": torch.ones((2, 4)),
        "relp": torch.zeros((2, 2, 4)),
        "token_bonds": torch.zeros((2, 2)),
    }

    # Default (False) keeps inference trunk gradient-free.
    grad_flags.clear()
    _, s_default, _ = OpenDDE.get_pairformer_output(stub, features, N_cycle=2)
    assert grad_flags == [False, False]
    assert not s_default.requires_grad

    # Explicit True enables gradients on the last cycle only.
    grad_flags.clear()
    _, s_train, _ = OpenDDE.get_pairformer_output(
        stub, features, N_cycle=2, enable_grad_last_cycle=True
    )
    assert grad_flags == [False, True]
    assert s_train.requires_grad
    s_train.sum().backward()
    assert pairformer.weight.grad is not None
    assert torch.any(pairformer.weight.grad != 0)


def _tiny_opendde_config():
    cfg = build_inference_config(model_name="opendde_v2", fill_required_with_null=True)
    cfg.c_s = 32
    cfg.c_z = 32
    cfg.c_token = 16
    cfg.c_s_inputs = 81
    cfg.c_atom = 16
    cfg.c_atompair = 8
    cfg.n_blocks = 1
    cfg.no_bins = 8
    cfg.hidden_scale_up = False
    cfg.triangle_multiplicative = "torch"
    cfg.triangle_attention = "torch"
    cfg.enable_diffusion_shared_vars_cache = False
    cfg.enable_efficient_fusion = False

    cfg.model.N_cycle = 2
    cfg.model.input_embedder.c_atom = 16
    cfg.model.input_embedder.c_atompair = 8
    cfg.model.input_embedder.c_token = 16
    cfg.model.relative_position_encoding.c_z = 32
    cfg.model.template_embedder.c = 16
    cfg.model.template_embedder.c_z = 32
    cfg.model.template_embedder.n_blocks = 1
    cfg.model.template_embedder.hidden_scale_up = False
    cfg.model.msa_module.c_m = 16
    cfg.model.msa_module.c_z = 32
    cfg.model.msa_module.c_s_inputs = 81
    cfg.model.msa_module.n_blocks = 1
    cfg.model.msa_module.hidden_scale_up = False
    cfg.data.msa.msa_depth = 1
    cfg.model.pairformer.n_blocks = 1
    cfg.model.pairformer.c_z = 32
    cfg.model.pairformer.c_s = 32
    cfg.model.pairformer.n_heads = 4
    cfg.model.pairformer.hidden_scale_up = False
    cfg.model.structural_token_expansion.structural_refiner.n_blocks = 1
    cfg.model.structural_token_expansion.structural_refiner.n_heads = 4
    cfg.model.structural_token_expansion.structural_refiner.hidden_scale_up = False
    cfg.model.diffusion_module.c_token = 32
    cfg.model.diffusion_module.c_atom = 16
    cfg.model.diffusion_module.c_atompair = 8
    cfg.model.diffusion_module.c_z = 32
    cfg.model.diffusion_module.c_z_pair_diffusion = 16
    cfg.model.diffusion_module.c_s = 32
    cfg.model.diffusion_module.c_s_inputs = 81
    cfg.model.diffusion_module.atom_encoder.n_blocks = 1
    cfg.model.diffusion_module.atom_encoder.n_heads = 2
    cfg.model.diffusion_module.transformer.n_blocks = 1
    cfg.model.diffusion_module.transformer.n_heads = 4
    cfg.model.diffusion_module.atom_decoder.n_blocks = 1
    cfg.model.diffusion_module.atom_decoder.n_heads = 2
    cfg.model.confidence_head.c_z = 32
    cfg.model.confidence_head.c_s = 32
    cfg.model.confidence_head.c_s_inputs = 81
    cfg.model.confidence_head.n_blocks = 1
    cfg.model.confidence_head.hidden_scale_up = False
    cfg.model.distogram_head.c_z = 32
    cfg.model.distogram_head.no_bins = 8
    cfg.confidence.distogram.no_bins = 8
    return cfg


def _tiny_sample() -> dict:
    n_token = 3
    n_atom = 6
    restype = torch.zeros((n_token, 32), dtype=torch.float32)
    restype[torch.arange(n_token), torch.tensor([0, 1, 2])] = 1.0
    ref_element = torch.zeros((n_atom, 128), dtype=torch.long)
    ref_element[:, 6] = 1
    ref_atom_name_chars = torch.zeros((n_atom, 4, 64), dtype=torch.long)
    ref_atom_name_chars[:, :, 0] = 1
    rep_mask = torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.long)

    features = {
        "token_index": torch.arange(n_token, dtype=torch.long),
        "residue_index": torch.arange(1, n_token + 1, dtype=torch.long),
        "asym_id": torch.zeros(n_token, dtype=torch.long),
        "entity_id": torch.zeros(n_token, dtype=torch.long),
        "sym_id": torch.zeros(n_token, dtype=torch.long),
        "restype": restype,
        "token_bonds": torch.zeros((n_token, n_token), dtype=torch.float32),
        "ref_pos": torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.5, 0.0, 0.0],
                [3.0, 0.5, 0.0],
                [4.2, 1.0, 0.5],
                [5.5, 0.0, 1.0],
                [6.5, 1.0, 1.5],
            ],
            dtype=torch.float32,
        ),
        "ref_charge": torch.zeros(n_atom, dtype=torch.long),
        "ref_mask": torch.ones(n_atom, dtype=torch.long),
        "ref_element": ref_element,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ref_space_uid": torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long),
        "atom_to_token_idx": torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long),
        "atom_to_tokatom_idx": torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long),
        "has_frame": torch.zeros(n_token, dtype=torch.long),
        "frame_atom_index": torch.full((n_token, 3), -1, dtype=torch.long),
        "distogram_rep_atom_mask": rep_mask,
        "pae_rep_atom_mask": rep_mask.clone(),
        "parent_residue_idx": torch.arange(n_token, dtype=torch.long),
        "subtoken_role_id": torch.ones(n_token, dtype=torch.long),
        "structural_token_index": torch.arange(n_token, dtype=torch.long),
        "atom_to_structural_token_idx": torch.tensor(
            [0, 0, 1, 1, 2, 2], dtype=torch.long
        ),
        "atom_to_structural_tokatom_idx": torch.tensor(
            [0, 1, 0, 1, 0, 1], dtype=torch.long
        ),
        "structural_distogram_rep_atom_mask": rep_mask.clone(),
        "structural_pae_rep_atom_mask": rep_mask.clone(),
        "structural_has_frame": torch.zeros(n_token, dtype=torch.long),
        "structural_frame_atom_index": torch.full((n_token, 3), -1, dtype=torch.long),
        "structural_polymer_type": torch.ones(n_token, dtype=torch.long),
        "prev_parent_residue_idx": torch.tensor([-1, 0, 1], dtype=torch.long),
        "next_parent_residue_idx": torch.tensor([1, 2, -1], dtype=torch.long),
    }
    features = make_dummy_feature(features, dummy_feats=("msa", "template"))
    features = data_type_transform(features)
    labels = {
        "coordinate": features["ref_pos"].clone(),
        "coordinate_mask": torch.ones(n_atom, dtype=torch.long),
    }
    return {
        "name": "tiny",
        "input_feature_dict": features,
        "label_dict": labels,
        "N_token": n_token,
        "N_atom": n_atom,
    }


@pytest.mark.parametrize("trainable", ["diffusion", "all"])
def test_finetune_step_real_tiny_opendde_updates_and_strict_reload(tmp_path, trainable):
    torch.manual_seed(0)
    cfg = _tiny_opendde_config()
    model = OpenDDE(cfg)
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}

    params = configure_trainable_parameters(model, trainable)
    optimizer = torch.optim.AdamW(params, lr=1e-2, weight_decay=0.0)
    optimizer.zero_grad(set_to_none=True)

    loss, metrics = finetune_step(
        model,
        _tiny_sample(),
        device=torch.device("cpu"),
        autocast=nullcontext(),
        noise_sampler=TrainingNoiseSampler(sigma_data=cfg.sigma_data),
        trainable=trainable,
        n_cycle=2,
        diffusion_samples=2,
    )
    assert torch.isfinite(loss)
    assert metrics["loss"] > 0.0
    loss.backward()
    optimizer.step()

    def _any_changed(prefix: str) -> bool:
        return any(
            not torch.equal(before[key], value)
            for key, value in model.state_dict().items()
            if key.startswith(prefix)
        )

    assert _any_changed("diffusion_module.")
    assert not _any_changed("confidence_head.")
    assert not _any_changed("constraint_embedder.")
    assert torch.equal(
        before["diffusion_module.diffusion_conditioning.fourier_embedding.w"],
        model.state_dict()[
            "diffusion_module.diffusion_conditioning.fourier_embedding.w"
        ],
    )
    if trainable == "diffusion":
        assert not _any_changed("pairformer_stack.")
        assert not _any_changed("distogram_head.")
    else:
        assert _any_changed("pairformer_stack.")
        assert _any_changed("distogram_head.")

    ckpt_path = save_checkpoint(model, tmp_path / f"{trainable}.pt")
    reloaded = OpenDDE(_tiny_opendde_config())
    built = [name for name in OpenDDE.TRAINING_ONLY_MODULES if hasattr(reloaded, name)]
    reloaded.load_state_dict(
        inference_model_state(load_checkpoint_file(ckpt_path), keep=built),
        strict=True,
    )
    for key, expected in model.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[key], expected)
