# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research

"""Regression tests for custom SMILES/FILE ligand registration and TFG geometry features."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch
from biotite.structure import AtomArray, BondList
from rdkit import Chem
from rdkit.Chem import AllChem

from opendde.data.core import ccd, geometry_featurizer
from opendde.data.core.geometry_featurizer import GeometryFeaturizer
from opendde.data.inference import json_parser
from opendde.data.inference.json_to_feature import SampleDictToFeatures
from opendde.tfg.config import default_guidance_config, parse_tfg_config
from opendde.tfg.engine import validate_features
from opendde.tfg.potentials import (
    ChiralAtomPotential,
    PairwiseDistancePotential,
    StereoBondPotential,
)

S_IBUPROFEN_SMILES = "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1"
CORTISOL_SMILES = (
    "C[C@]12CCC(=O)C=C1CC[C@@H]3[C@@H]2[C@H](C[C@]4([C@H]3CC[C@@]4(C(=O)CO)O)C)O"
)
SUCROSE_SMILES = (
    "OC[C@H]1O[C@H](O[C@]2(CO)O[C@H](CO)[C@@H](O)[C@@H]2O)[C@H](O)[C@@H](O)[C@@H]1O"
)
# PubChem CID 5282448 (25 specified stereocenters, sulfated pentasaccharide)
FONDAPARINUX_SMILES = (
    "CO[C@@H]1[C@@H]([C@H]([C@@H]([C@H](O1)COS(=O)(=O)O)"
    "O[C@H]2[C@@H]([C@H]([C@@H]([C@@H](O2)C(=O)O)"
    "O[C@@H]3[C@@H]([C@H]([C@@H]([C@H](O3)COS(=O)(=O)O)"
    "O[C@H]4[C@@H]([C@H]([C@@H]([C@H](O4)C(=O)O)"
    "O[C@@H]5[C@@H]([C@H]([C@@H]([C@H](O5)COS(=O)(=O)O)O)O)NS(=O)(=O)O)"
    "O)O)OS(=O)(=O)O)NS(=O)(=O)O)O)OS(=O)(=O)O)O)NS(=O)(=O)O"
)
# Chiral center whose CIP priority depends on E vs Z alkene branches
EZ_DEPENDENT_CHIRAL_SMILES = r"C/C=C/[C@H](O)/C=C\C"


@pytest.fixture(autouse=True)
def _stub_ccd_lookups(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep tests self-contained when CI runs without downloaded CCD files."""
    monkeypatch.setattr(ccd, "get_mol_type", lambda _res_name: "ligand")
    monkeypatch.setattr(ccd, "get_one_letter_code", lambda _res_name: None)
    monkeypatch.setattr(ccd, "get_component_rdkit_mol", lambda _code: None)
    ccd.get_ccd_ref_info.cache_clear()
    geometry_featurizer.get_ccd_geometry_features.cache_clear()
    yield
    ccd.get_ccd_ref_info.cache_clear()
    geometry_featurizer.get_ccd_geometry_features.cache_clear()


def _ligand_job(ligand_specs: list[tuple[str, int]], name: str = "custom_lig") -> dict:
    return {
        "name": name,
        "sequences": [
            {"ligand": {"ligand": lig, "count": count}} for lig, count in ligand_specs
        ],
    }


def _chiral_energy(feats: dict[str, torch.Tensor], coords: torch.Tensor) -> float:
    return float(ChiralAtomPotential().energy(coords.unsqueeze(0), feats).item())


@pytest.mark.parametrize(
    ("name", "smiles", "expected_centers"),
    [
        ("s_ibuprofen", S_IBUPROFEN_SMILES, 1),
        ("cortisol", CORTISOL_SMILES, 7),
        ("sucrose", SUCROSE_SMILES, 9),
        ("fondaparinux", FONDAPARINUX_SMILES, 25),
    ],
)
def test_custom_smiles_registers_ccd_mols_and_populates_tfg_geometry(
    name: str, smiles: str, expected_centers: int
) -> None:
    builder = SampleDictToFeatures(
        _ligand_job([(smiles, 1)], name=name), extract_features_for_tfg=True
    )

    assert "l01" in builder.input_dict["ccd_mols"]
    assert "mol" not in builder.input_dict["sequences"][0]["ligand"]
    mol = builder.input_dict["ccd_mols"]["l01"]
    assert hasattr(mol, "atom_map")
    assert mol.ref_conf_id == 0
    assert mol.ref_mask.shape == (mol.GetNumAtoms(),)

    feats, atom_array, _ = builder.get_feature_dict()
    chiral_index = feats["chiral_index"]
    assert chiral_index.ndim == 2 and chiral_index.shape[0] == 4
    unique_centers = torch.unique(chiral_index[3])
    assert len(unique_centers) == expected_centers
    assert int(chiral_index.max()) < len(atom_array)
    assert feats["pairwise_distance_index"].shape[1] > 0
    assert feats["experimental_torsion_index"].shape[1] > 0

    ref_pos = feats["ref_pos"].to(torch.float32)
    assert _chiral_energy(feats, ref_pos) == pytest.approx(0.0, abs=1e-5)
    assert _chiral_energy(feats, -ref_pos) > 0.1
    assert (
        float(PairwiseDistancePotential().energy(ref_pos.unsqueeze(0), feats).item())
        >= 0.0
    )


def test_runtime_chiral_projection_and_tfg_feature_validation() -> None:
    """Default TFG config drives chirality via ChiralAtomPotential.project()."""
    feats, _, _ = SampleDictToFeatures(
        _ligand_job([(S_IBUPROFEN_SMILES, 1)], name="proj_check"),
        extract_features_for_tfg=True,
    ).get_feature_dict()

    tfg_cfg = parse_tfg_config(default_guidance_config())
    validate_features(feats, tfg_cfg.terms)

    potential = ChiralAtomPotential()
    inverted = (-feats["ref_pos"].to(torch.float32)).unsqueeze(0)
    energy_before = float(potential.energy(inverted, feats).item())
    assert energy_before > 0.1

    delta_x = potential.project(inverted, feats)
    assert torch.isfinite(delta_x).all()
    assert float(delta_x.abs().max().item()) > 0.0
    energy_after = float(potential.energy(inverted + delta_x, feats).item())
    assert energy_after < energy_before


def test_custom_smiles_ez_dependent_center_and_stereo_bond_orientations() -> None:
    # Chiral center whose CIP depends on E vs Z alkene branches must succeed both
    # with TFG enabled and with TFG disabled.
    for tfg_on in (True, False):
        feats_ez, _, _ = SampleDictToFeatures(
            _ligand_job([(EZ_DEPENDENT_CHIRAL_SMILES, 1)], name="ez_chiral"),
            extract_features_for_tfg=tfg_on,
        ).get_feature_dict()
        if tfg_on:
            assert len(torch.unique(feats_ez["chiral_index"][3])) == 1
            assert feats_ez["stereo_bond_index"].shape == (4, 2)
            assert set(feats_ez["stereo_bond_orientation"].tolist()) == {0.0, 1.0}

    # Explicit E vs Z alkenes yield opposite orientations and zero energy on ref_pos.
    feats_e, _, _ = SampleDictToFeatures(
        _ligand_job([("C/C=C/C", 1)], name="e_butene"), extract_features_for_tfg=True
    ).get_feature_dict()
    feats_z, _, _ = SampleDictToFeatures(
        _ligand_job([(r"C/C=C\C", 1)], name="z_butene"), extract_features_for_tfg=True
    ).get_feature_dict()
    assert feats_e["stereo_bond_index"].shape == (4, 1)
    assert feats_z["stereo_bond_index"].shape == (4, 1)
    assert feats_e["stereo_bond_orientation"].tolist() == [1.0]
    assert feats_z["stereo_bond_orientation"].tolist() == [0.0]
    assert feats_e["chiral_index"].shape == (4, 0)

    sb_pot = StereoBondPotential()
    assert float(
        sb_pot.energy(feats_e["ref_pos"].to(torch.float32).unsqueeze(0), feats_e).item()
    ) == pytest.approx(0.0, abs=1e-5)
    assert float(
        sb_pot.energy(feats_z["ref_pos"].to(torch.float32).unsqueeze(0), feats_z).item()
    ) == pytest.approx(0.0, abs=1e-5)

    # Achiral aromatic ligand populates distance & planarity without failing.
    feats_ba, _, _ = SampleDictToFeatures(
        _ligand_job([("O=C(O)c1ccccc1", 1)], name="benzoic_acid"),
        extract_features_for_tfg=True,
    ).get_feature_dict()
    assert feats_ba["chiral_index"].shape == (4, 0)
    assert feats_ba["pairwise_distance_index"].shape[1] > 0
    assert feats_ba["planar_improper_index"].shape[1] > 0

    # Unspecified stereocenter must not trigger a false CIP mismatch error.
    feats_unspec, _, _ = SampleDictToFeatures(
        _ligand_job([("CC(O)F", 1)], name="racemic"), extract_features_for_tfg=True
    ).get_feature_dict()
    assert feats_unspec["chiral_index"].shape == (4, 0)

    # Partially specified ligand enforces only the specified center without failing.
    feats_partial, _, _ = SampleDictToFeatures(
        _ligand_job([("C[C@H](O)C(O)F", 1)], name="partial"),
        extract_features_for_tfg=True,
    ).get_feature_dict()
    assert len(torch.unique(feats_partial["chiral_index"][3])) == 1


def test_custom_smiles_metal_salt_covalent_and_sulfoxide_edge_cases() -> None:
    # Metal-containing custom SMILES (salt) skips RDKit geometry cleanly.
    feats_salt, _, _ = SampleDictToFeatures(
        _ligand_job([("CC(C)Cc1ccc([C@H](C)C(=O)[O-])cc1.[Na+]", 1)], name="na_salt"),
        extract_features_for_tfg=True,
    ).get_feature_dict()
    assert feats_salt["chiral_index"].shape == (4, 0)

    # Covalent atom-mapped SMILES preserves atom_map_to_atom_name and chiral constraints.
    builder_cov = SampleDictToFeatures(
        _ligand_job([("[CH3:1][C@H](O)CC", 1)], name="cov_lig"),
        extract_features_for_tfg=True,
    )
    lig_info = builder_cov.input_dict["sequences"][0]["ligand"]
    assert 1 in lig_info["atom_map_to_atom_name"]
    feats_cov, _, _ = builder_cov.get_feature_dict()
    assert len(torch.unique(feats_cov["chiral_index"][3])) == 1

    # 3-coordinate non-carbon stereocenter (chiral sulfoxide).
    feats_so, _, _ = SampleDictToFeatures(
        _ligand_job([("C[S@](=O)CC", 1)], name="sulfoxide"),
        extract_features_for_tfg=True,
    ).get_feature_dict()
    assert len(torch.unique(feats_so["chiral_index"][3])) == 1


@pytest.mark.parametrize(
    ("suffix", "with_hydrogens"),
    [(".sdf", False), (".mol", False), (".pdb", False), (".pdb", True)],
)
def test_custom_ligand_file_preserves_3d_chirality(
    tmp_path: Path, suffix: str, with_hydrogens: bool
) -> None:
    mol = Chem.AddHs(Chem.MolFromSmiles(S_IBUPROFEN_SMILES))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    mol_to_write = mol if with_hydrogens else Chem.RemoveHs(mol)

    lig_path = tmp_path / f"s_ibuprofen_{'h' if with_hydrogens else 'noh'}{suffix}"
    if suffix == ".sdf":
        writer = Chem.SDWriter(str(lig_path))
        writer.write(mol_to_write)
        writer.close()
    elif suffix == ".mol":
        Chem.MolToMolFile(mol_to_write, str(lig_path))
    else:
        Chem.MolToPDBFile(mol_to_write, str(lig_path))

    builder = SampleDictToFeatures(
        _ligand_job([(f"FILE_{lig_path}", 1)], name=f"file_{suffix[1:]}"),
        extract_features_for_tfg=True,
    )
    assert "l01" in builder.input_dict["ccd_mols"]

    feats, _, _ = builder.get_feature_dict()
    assert len(torch.unique(feats["chiral_index"][3])) == 1
    assert feats["pairwise_distance_index"].shape[1] > 0

    ref_pos = feats["ref_pos"].to(torch.float32)
    assert _chiral_energy(feats, ref_pos) == pytest.approx(0.0, abs=1e-5)
    assert _chiral_energy(feats, -ref_pos) > 0.1


def test_multicopy_multijob_isolation_and_zero_global_cache_or_rng_leak() -> None:
    # Multi-copy + multi-ligand indexing within a single job.
    builder = SampleDictToFeatures(
        _ligand_job([(S_IBUPROFEN_SMILES, 2), (SUCROSE_SMILES, 1)], name="multi"),
        extract_features_for_tfg=True,
    )
    assert set(builder.input_dict["ccd_mols"].keys()) == {"l01", "l02"}
    feats, atom_array, _ = builder.get_feature_dict()
    assert len(torch.unique(feats["chiral_index"][3])) == 2 * 1 + 9
    assert int(feats["chiral_index"].max()) < len(atom_array)

    # Sequential jobs reusing l01 without clearing caches must not collide or
    # pollute process-global CCD lru_caches.
    feats_1, _, _ = SampleDictToFeatures(
        _ligand_job([(S_IBUPROFEN_SMILES, 1)], name="job1"),
        extract_features_for_tfg=True,
    ).get_feature_dict()
    builder_2 = SampleDictToFeatures(
        _ligand_job([(FONDAPARINUX_SMILES, 1)], name="job2"),
        extract_features_for_tfg=True,
    )
    atom_array_2 = builder_2.get_atom_array()

    # GeometryFeaturizer on a high-symmetry custom ligand (Fondaparinux) must not
    # consume global NumPy RNG state (preserving TFG-on vs TFG-off RNG isolation).
    np.random.seed(12345)
    rng_before = np.random.get_state()
    geo_feats_2 = GeometryFeaturizer(
        atom_array_2,
        ccd_mols=builder_2.input_dict["ccd_mols"],
        exclude_std_residue=True,
    ).get_features()
    rng_after = np.random.get_state()

    assert len(torch.unique(feats_1["chiral_index"][3])) == 1
    assert len(torch.unique(geo_feats_2["chiral_index"][3])) == 25
    assert ccd.get_ccd_ref_info.cache_info().currsize == 0
    assert geometry_featurizer.get_ccd_geometry_features.cache_info().currsize == 0
    assert rng_before[0] == rng_after[0]
    assert np.array_equal(rng_before[1], rng_after[1])
    assert rng_before[2:] == rng_after[2:]


def test_protein_plus_custom_ligand_global_index_offset() -> None:
    """Custom ligand TFG indices must be offset past preceding standard protein atoms."""
    n_protein_atoms = 12
    protein = AtomArray(n_protein_atoms)
    protein.chain_id[:] = "A"
    protein.res_id[:] = np.repeat(np.arange(1, 4), 4)
    protein.res_name[:] = "ALA"
    protein.atom_name[:] = np.tile(["N", "CA", "C", "O"], 3)
    protein.element[:] = np.tile(["N", "C", "C", "O"], 3)
    protein.hetero[:] = False
    protein.coord[:] = np.zeros((n_protein_atoms, 3), dtype=np.float32)

    builder = SampleDictToFeatures(
        _ligand_job([(CORTISOL_SMILES, 1)], name="cofold_offset"),
        extract_features_for_tfg=False,
    )
    lig_array = builder.build_full_atom_array()
    lig_minimal = AtomArray(len(lig_array))
    lig_minimal.chain_id[:] = "B"
    lig_minimal.res_id[:] = 1
    lig_minimal.res_name[:] = lig_array.res_name
    lig_minimal.atom_name[:] = lig_array.atom_name
    lig_minimal.element[:] = lig_array.element
    lig_minimal.hetero[:] = True
    lig_minimal.coord[:] = lig_array.coord

    complex_atoms = protein + lig_minimal
    chain_ids = np.concatenate(
        [
            np.zeros(n_protein_atoms, dtype=np.int64),
            np.ones(len(lig_minimal), dtype=np.int64),
        ]
    )
    complex_atoms.set_annotation("asym_id_int", chain_ids)
    complex_atoms.set_annotation("entity_id_int", chain_ids)
    complex_atoms.bonds = BondList(len(complex_atoms))
    feats = GeometryFeaturizer(
        complex_atoms,
        ccd_mols=builder.input_dict["ccd_mols"],
        exclude_std_residue=True,
    ).get_features()

    chiral_index = feats["chiral_index"]
    assert len(torch.unique(chiral_index[3])) == 7
    assert int(chiral_index.min()) >= n_protein_atoms
    assert int(chiral_index.max()) < len(complex_atoms)
    assert int(feats["pairwise_distance_index"].min()) >= n_protein_atoms

    coords = torch.tensor(complex_atoms.coord, dtype=torch.float32)
    assert _chiral_energy(feats, coords) == pytest.approx(0.0, abs=1e-5)
    assert _chiral_energy(feats, -coords) > 0.1


def test_tfg_disabled_skips_geometry_features_for_custom_ligand() -> None:
    feats, _, _ = SampleDictToFeatures(
        _ligand_job([(S_IBUPROFEN_SMILES, 1)], name="no_tfg"),
        extract_features_for_tfg=False,
    ).get_feature_dict()
    assert "chiral_index" not in feats


def test_geometry_featurizer_fails_fast_when_custom_ligand_ccd_mol_missing() -> None:
    builder = SampleDictToFeatures(
        _ligand_job([(S_IBUPROFEN_SMILES, 1)], name="missing_ref"),
        extract_features_for_tfg=False,
    )
    atom_array = builder.get_atom_array()

    with pytest.raises(ValueError, match="Missing RDKit geometry reference"):
        GeometryFeaturizer(
            atom_array, ccd_mols=None, exclude_std_residue=True
        ).get_features()


def test_geometry_featurizer_fails_fast_when_custom_ligand_extraction_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = SampleDictToFeatures(
        _ligand_job([(S_IBUPROFEN_SMILES, 1)], name="broken_extract"),
        extract_features_for_tfg=False,
    )
    atom_array = builder.get_atom_array()
    ccd_mols = builder.input_dict["ccd_mols"]

    def _boom(_mol):
        raise RuntimeError("synthetic extraction failure")

    monkeypatch.setattr(geometry_featurizer, "extract_chiral_dihedral_from_mol", _boom)
    with pytest.raises(RuntimeError, match="synthetic extraction failure"):
        GeometryFeaturizer(
            atom_array, ccd_mols=ccd_mols, exclude_std_residue=True
        ).get_features()


def test_geometry_featurizer_fails_fast_when_chiral_constraint_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = SampleDictToFeatures(
        _ligand_job([(S_IBUPROFEN_SMILES, 1)], name="missing_chiral"),
        extract_features_for_tfg=False,
    )
    atom_array = builder.get_atom_array()
    ccd_mols = builder.input_dict["ccd_mols"]

    monkeypatch.setattr(
        geometry_featurizer,
        "extract_chiral_dihedral_from_mol",
        lambda _mol: {"chiral_index": [], "chiral_orientation": []},
    )
    with pytest.raises(ValueError, match="missing TFG chiral constraints"):
        GeometryFeaturizer(
            atom_array, ccd_mols=ccd_mols, exclude_std_residue=True
        ).get_features()


def test_find_3d_cip_mismatches_detects_inverted_enantiomer_and_ez_flip() -> None:
    input_mol = Chem.MolFromSmiles(S_IBUPROFEN_SMILES)
    embedded_mol = Chem.AddHs(input_mol)
    assert AllChem.EmbedMolecule(embedded_mol, randomSeed=42) == 0
    assert json_parser._find_3d_cip_mismatches(input_mol, embedded_mol) == []

    # Reflect coordinates through the origin to invert the chiral center.
    inverted_mol = Chem.Mol(embedded_mol)
    conf = inverted_mol.GetConformer(0)
    for idx in range(inverted_mol.GetNumAtoms()):
        pos = conf.GetAtomPosition(idx)
        conf.SetAtomPosition(idx, (-pos.x, -pos.y, -pos.z))
    assert len(json_parser._find_3d_cip_mismatches(input_mol, inverted_mol)) == 1

    # Comparing E-2-butene SMILES against a Z-2-butene 3D conformer must flag mismatch.
    e_mol = Chem.MolFromSmiles("C/C=C/C")
    z_embedded = Chem.AddHs(Chem.MolFromSmiles(r"C/C=C\C"))
    assert AllChem.EmbedMolecule(z_embedded, randomSeed=42) == 0
    assert len(json_parser._find_3d_cip_mismatches(e_mol, z_embedded)) > 0


def test_smiles_embed_retries_on_cip_mismatch_and_fails_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"n": 0}

    def fail_once(_input_mol, _embedded_mol):
        calls["n"] += 1
        return [8] if calls["n"] == 1 else []

    monkeypatch.setattr(json_parser, "_find_3d_cip_mismatches", fail_once)
    atom_info = json_parser.smiles_to_atom_info(S_IBUPROFEN_SMILES)
    assert calls["n"] == 2
    assert "mol" in atom_info

    monkeypatch.setattr(json_parser, "_find_3d_cip_mismatches", lambda _in, _emb: [8])
    with pytest.raises(ValueError, match="Embedded 3D reference conformer"):
        json_parser.smiles_to_atom_info(S_IBUPROFEN_SMILES)
