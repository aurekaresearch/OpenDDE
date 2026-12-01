# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
import os

import numpy as np
import pytest
import torch
from biotite.structure import AtomArray, BondList

from opendde.config.common.paths import default_root_dir
from opendde.config.inference import build_inference_config
from opendde.data.constants import GAP, RES_ATOMS_DICT, STD_RESIDUES
from opendde.data.core import ccd
from opendde.data.design.target_schema import LOCAL_BACKBONE_SPEC
from opendde.data.inference import featurizer
from opendde.data.inference.featurizer import InferenceFeaturizer
from opendde.data.inference.json_to_feature import SampleDictToFeatures


def _build_chain(mol_type: str, middle_res_name: str | None = None) -> AtomArray:
    spec = LOCAL_BACKBONE_SPEC[mol_type]
    default_res = {"protein": "ALA", "rna": "A", "dna": "DA"}[mol_type]
    extra_atoms = (
        [("CB", "C")] if mol_type == "protein" else [("OP3", "O"), ("N9", "N")]
    )
    rows = []
    for res_id in (1, 2, 3):
        res_name = (
            middle_res_name
            if (res_id == 2 and middle_res_name is not None)
            else default_res
        )
        for atom_name, elem in zip(spec.atom_names, spec.elements):
            rows.append((res_id, res_name, atom_name, elem))
        for atom_name, elem in extra_atoms:
            rows.append((res_id, res_name, atom_name, elem))

    n_atoms = len(rows)
    atoms = AtomArray(n_atoms)
    atoms.coord = np.arange(n_atoms * 3, dtype=np.float32).reshape(n_atoms, 3)
    atoms.chain_id = np.full(n_atoms, "A")
    atoms.res_id = np.array([r[0] for r in rows], dtype=int)
    atoms.res_name = np.array([r[1] for r in rows])
    atoms.atom_name = np.array([r[2] for r in rows])
    atoms.element = np.array([r[3] for r in rows])
    atoms.hetero = np.zeros(n_atoms, dtype=bool)
    atoms.set_annotation("mol_type", np.full(n_atoms, mol_type))
    atoms.set_annotation("label_asym_id", np.full(n_atoms, "A"))
    atoms.set_annotation("label_entity_id", np.full(n_atoms, "1"))
    atoms.set_annotation("cano_seq_resname", atoms.res_name.copy())
    atoms.set_annotation("asym_id_int", np.zeros(n_atoms, dtype=int))
    atoms.set_annotation("entity_id_int", np.zeros(n_atoms, dtype=int))
    atoms.set_annotation("sym_id_int", np.zeros(n_atoms, dtype=int))
    atoms.set_annotation("entity_mol_id", np.zeros(n_atoms, dtype=int))
    atoms.set_annotation("mol_id", np.zeros(n_atoms, dtype=int))
    atoms.set_annotation("mol_atom_index", np.arange(n_atoms, dtype=int))
    atoms.set_annotation("ref_space_uid", atoms.res_id.copy())
    atoms.set_annotation("ref_pos", atoms.coord.copy())
    atoms.set_annotation("ref_mask", np.ones(n_atoms, dtype=int))
    atoms.set_annotation("ref_charge", np.zeros(n_atoms, dtype=int))
    atoms.set_annotation("is_resolved", np.ones(n_atoms, dtype=bool))
    atoms.set_annotation("modified_res_mask", np.zeros(n_atoms, dtype=int))
    atoms.set_annotation("resolution", np.full(n_atoms, 2.0))
    for name in ("protein", "rna", "dna", "ligand"):
        atoms.set_annotation(f"is_{name}", np.full(n_atoms, int(name == mol_type)))

    rep = (atoms.atom_name == spec.rep_name).astype(int)
    for mask_name in (
        "centre_atom_mask",
        "distogram_rep_atom_mask",
        "plddt_m_rep_atom_mask",
        "pae_rep_atom_mask",
    ):
        atoms.set_annotation(mask_name, rep.copy())

    tokatom = [RES_ATOMS_DICT.get(r[1], {}).get(r[2], 0) for r in rows]
    atoms.set_annotation("tokatom_idx", np.array(tokatom, dtype=int))
    atoms.bonds = BondList(n_atoms)
    return atoms


def _inference_data(monkeypatch, atom_array):
    monkeypatch.setattr(
        SampleDictToFeatures, "get_atom_array", lambda _self: atom_array
    )
    monkeypatch.setattr(
        featurizer.InferenceTemplateFeaturizer,
        "make_template_feature",
        lambda **_kwargs: {},
    )
    job_featurizer = object.__new__(InferenceFeaturizer)
    job_featurizer.configs = build_inference_config(fill_required_with_null=True)
    job_featurizer.use_msa = False
    job_featurizer.use_template = False
    job_featurizer.online_template_featurizer = None
    job_featurizer.msa_pair_as_unpair = True
    job_featurizer.use_rna_msa = True
    data, out_atom_array = job_featurizer.featurize({"name": "x", "sequences": []})
    return data["input_feature_dict"], out_atom_array


@pytest.mark.parametrize(
    ("mol_type", "unknown_name"),
    [("protein", "UNK"), ("rna", "N"), ("dna", "DN")],
)
def test_inference_unknown_residue_sanitizes_backbone_and_msa(
    monkeypatch, mol_type, unknown_name
):
    spec = LOCAL_BACKBONE_SPEC[mol_type]
    actual, atom_array = _inference_data(
        monkeypatch, _build_chain(mol_type, unknown_name)
    )

    middle_atoms = atom_array[atom_array.res_id == 2]
    assert tuple(middle_atoms.atom_name.tolist()) == spec.atom_names
    assert actual["restype"][1].argmax().item() == STD_RESIDUES[unknown_name]
    assert actual["msa"][0, 1].item() == STD_RESIDUES[unknown_name]
    if actual["msa"].shape[0] > 1:
        assert torch.all(actual["msa"][1:, 1] == GAP["-"])


def test_inference_without_unknown_residues_skips_sanitizer(monkeypatch):
    def fail(*_args, **_kwargs):
        raise AssertionError("sanitizer must not run without unknown residues")

    monkeypatch.setattr(featurizer, "sanitize_masked_external_features", fail)

    actual, _ = _inference_data(monkeypatch, _build_chain("protein"))

    assert actual["msa"][0].tolist() == actual["restype"].argmax(dim=-1).tolist()


_CCD_COMPONENTS = os.path.join(default_root_dir(), "common", "components.cif")


@pytest.fixture
def real_ccd():
    if not os.path.exists(_CCD_COMPONENTS):
        pytest.skip("CCD components.cif is unavailable")
    previous = (ccd.COMPONENTS_FILE, ccd.RKDIT_MOL_PKL)
    ccd.set_ccd_cache_paths(_CCD_COMPONENTS, _CCD_COMPONENTS + ".rdkit_mol.pkl")
    yield
    ccd.set_ccd_cache_paths(*previous)


def _real_sample(*sequences):
    return {"name": "x", "sequences": list(sequences)}


_PROTEIN_AXA = {"proteinChain": {"sequence": "AXA", "count": 1}}
_RNA_ANA = {"rnaSequence": {"sequence": "ANA", "count": 1}}
_DNA_ANA = {"dnaSequence": {"sequence": "ANA", "count": 1}}
_ATP = {"ligand": {"ligand": "CCD_ATP", "count": 1}}


@pytest.mark.parametrize(
    ("sequence", "unknown_name"),
    [
        (_PROTEIN_AXA, "UNK"),
        (_RNA_ANA, "N"),
        (_DNA_ANA, "DN"),
    ],
)
def test_real_inference_atom_array_handles_unknown_residue(
    real_ccd, monkeypatch, sequence, unknown_name
):
    actual, atom_array = _real_inference_data(monkeypatch, sequence)

    assert actual["restype"][1].argmax().item() == STD_RESIDUES[unknown_name]
    assert actual["msa"][0, 1].item() == STD_RESIDUES[unknown_name]
    assert "res_perm" not in atom_array._annot


def test_real_inference_unknown_residue_with_unmasked_ligand(real_ccd, monkeypatch):
    actual, atom_array = _real_inference_data(monkeypatch, _PROTEIN_AXA, _ATP)

    assert actual["restype"][1].argmax().item() == STD_RESIDUES["UNK"]
    assert actual["is_ligand"].bool().any()
    assert "ATP" in atom_array.res_name


def _real_inference_data(monkeypatch, *sequences):
    monkeypatch.setattr(
        featurizer.InferenceTemplateFeaturizer,
        "make_template_feature",
        lambda **_kwargs: {},
    )
    job_featurizer = object.__new__(InferenceFeaturizer)
    job_featurizer.configs = build_inference_config(fill_required_with_null=True)
    job_featurizer.use_msa = False
    job_featurizer.use_template = False
    job_featurizer.online_template_featurizer = None
    job_featurizer.msa_pair_as_unpair = True
    job_featurizer.use_rna_msa = True
    data, atom_array = job_featurizer.featurize(_real_sample(*sequences))
    return data["input_feature_dict"], atom_array
