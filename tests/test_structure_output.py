# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
import numpy as np
import pytest
import torch
from biotite.structure import AtomArray, BondList

from opendde.data import utils as data_utils


def _make_atom_array() -> AtomArray:
    atom_array = AtomArray(2)
    atom_array.coord = np.zeros((2, 3), dtype=np.float32)
    atom_array.set_annotation("is_resolved", np.array([True, False]))
    return atom_array


def _make_terminal_oxt_atom_array(
    *, externally_bonded_atom_name: str | None = None
) -> AtomArray:
    atom_names = ["N", "CA", "C", "O", "OXT"]
    has_external_atom = externally_bonded_atom_name is not None
    atom_array = AtomArray(len(atom_names) + int(has_external_atom))
    atom_array.atom_name[:5] = atom_names
    atom_array.res_name[:5] = "ALA"
    atom_array.chain_id[:5] = "A"
    atom_array.res_id[:5] = 1
    atom_array.element[:5] = ["N", "C", "C", "O", "O"]
    atom_array.set_annotation(
        "mol_type",
        np.array(["protein"] * 5 + (["ligand"] if has_external_atom else [])),
    )
    atom_array.set_annotation(
        "label_asym_id",
        np.array(["A"] * 5 + (["B"] if has_external_atom else [])),
    )

    ref_pos = np.array(
        [
            [-2.0, 0.5, 0.0],
            [-1.52, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.5, 1.15, 0.0],
            [0.5, -1.15, 0.0],
        ]
        + ([[0.0, 0.0, 0.0]] if has_external_atom else []),
        dtype=np.float32,
    )
    atom_array.coord = ref_pos.copy()
    atom_array.set_annotation("ref_pos", ref_pos)
    atom_array.set_annotation("ref_mask", np.ones(len(atom_array), dtype=int))

    bonds = [[1, 2, 1], [2, 3, 2], [2, 4, 1]]
    if externally_bonded_atom_name is not None:
        atom_array.atom_name[5] = "C1"
        atom_array.res_name[5] = "UNL"
        atom_array.chain_id[5] = "B"
        atom_array.res_id[5] = 1
        atom_array.element[5] = "C"
        bonds.append([atom_names.index(externally_bonded_atom_name), 5, 1])
    atom_array.bonds = BondList(len(atom_array), np.array(bonds, dtype=np.uint32))
    return atom_array


def test_save_structure_cif_does_not_save_wounresol_by_default(monkeypatch, tmp_path):
    saved_paths = []

    def fake_save_atoms_to_cif(output_cif_file, atom_array, entity_poly_type, pdb_id):
        saved_paths.append(output_cif_file)

    monkeypatch.setattr(data_utils, "save_atoms_to_cif", fake_save_atoms_to_cif)

    output_path = str(tmp_path / "model.cif")
    data_utils.save_structure_cif(
        atom_array=_make_atom_array(),
        pred_coordinate=torch.zeros((2, 3)),
        output_fpath=output_path,
        entity_poly_type={},
        pdb_id="test",
    )

    assert saved_paths == [output_path]


def test_save_structure_cif_can_save_wounresol_when_requested(monkeypatch, tmp_path):
    saved = []

    def fake_save_atoms_to_cif(output_cif_file, atom_array, entity_poly_type, pdb_id):
        saved.append((output_cif_file, len(atom_array)))

    monkeypatch.setattr(data_utils, "save_atoms_to_cif", fake_save_atoms_to_cif)

    output_path = str(tmp_path / "model.cif")
    data_utils.save_structure_cif(
        atom_array=_make_atom_array(),
        pred_coordinate=torch.zeros((2, 3)),
        output_fpath=output_path,
        entity_poly_type={},
        pdb_id="test",
        save_wo_unresolved=True,
    )

    assert saved == [
        (output_path, 2),
        (str(tmp_path / "model_wounresol.cif"), 1),
    ]


def test_save_structure_cif_repairs_detached_terminal_oxt(monkeypatch, tmp_path):
    atom_array = _make_terminal_oxt_atom_array()
    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    transformed_ref_pos = atom_array.ref_pos @ rotation.T + [10.0, 20.0, 30.0]
    pred_coordinate = torch.tensor(transformed_ref_pos)
    pred_coordinate[4] = torch.tensor([100.0, 100.0, 100.0])
    original_pred_coordinate = pred_coordinate.clone()
    saved = []

    monkeypatch.setattr(
        data_utils,
        "save_atoms_to_cif",
        lambda _path, output, _types, _id: saved.append(output.copy()),
    )

    data_utils.save_structure_cif(
        atom_array=atom_array,
        pred_coordinate=pred_coordinate,
        output_fpath=str(tmp_path / "model.cif"),
        entity_poly_type={"1": "polypeptide(L)"},
        pdb_id="test",
    )

    assert len(saved) == 1
    np.testing.assert_allclose(
        saved[0].coord[4],
        transformed_ref_pos[4],
        atol=1e-6,
    )
    torch.testing.assert_close(pred_coordinate, original_pred_coordinate)


def test_save_structure_cif_keeps_valid_terminal_oxt(monkeypatch, tmp_path):
    atom_array = _make_terminal_oxt_atom_array()
    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    saved = []

    monkeypatch.setattr(
        data_utils,
        "save_atoms_to_cif",
        lambda _path, output, _types, _id: saved.append(output.copy()),
    )

    data_utils.save_structure_cif(
        atom_array=atom_array,
        pred_coordinate=pred_coordinate,
        output_fpath=str(tmp_path / "model.cif"),
        entity_poly_type={"1": "polypeptide(L)"},
        pdb_id="test",
    )

    np.testing.assert_allclose(saved[0].coord, pred_coordinate.numpy(), atol=1e-6)


def test_save_structure_cif_repairs_coincident_terminal_oxygens(monkeypatch, tmp_path):
    atom_array = _make_terminal_oxt_atom_array()
    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    pred_coordinate[4] = pred_coordinate[3]
    saved = []

    monkeypatch.setattr(
        data_utils,
        "save_atoms_to_cif",
        lambda _path, output, _types, _id: saved.append(output.copy()),
    )

    data_utils.save_structure_cif(
        atom_array=atom_array,
        pred_coordinate=pred_coordinate,
        output_fpath=str(tmp_path / "model.cif"),
        entity_poly_type={"1": "polypeptide(L)"},
        pdb_id="test",
    )

    assert np.linalg.norm(saved[0].coord[3] - saved[0].coord[4]) >= 1.8


def test_save_structure_cif_repairs_stretched_terminal_oxt(monkeypatch, tmp_path):
    atom_array = _make_terminal_oxt_atom_array()
    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    pred_coordinate[4] = pred_coordinate[2] + pred_coordinate.new_tensor(
        [-1.9, 0.0, 0.0]
    )
    saved = []

    monkeypatch.setattr(
        data_utils,
        "save_atoms_to_cif",
        lambda _path, output, _types, _id: saved.append(output.copy()),
    )

    data_utils.save_structure_cif(
        atom_array=atom_array,
        pred_coordinate=pred_coordinate,
        output_fpath=str(tmp_path / "model.cif"),
        entity_poly_type={"1": "polypeptide(L)"},
        pdb_id="test",
    )

    c_oxt_distance = np.linalg.norm(saved[0].coord[2] - saved[0].coord[4])
    assert c_oxt_distance <= 1.7


def test_save_structure_cif_repairs_compressed_terminal_oxt(monkeypatch, tmp_path):
    atom_array = _make_terminal_oxt_atom_array()
    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    pred_coordinate[4] = pred_coordinate[2] + pred_coordinate.new_tensor(
        [-0.9, 0.0, 0.0]
    )
    saved = []

    monkeypatch.setattr(
        data_utils,
        "save_atoms_to_cif",
        lambda _path, output, _types, _id: saved.append(output.copy()),
    )

    data_utils.save_structure_cif(
        atom_array=atom_array,
        pred_coordinate=pred_coordinate,
        output_fpath=str(tmp_path / "model.cif"),
        entity_poly_type={"1": "polypeptide(L)"},
        pdb_id="test",
    )

    c_oxt_distance = np.linalg.norm(saved[0].coord[2] - saved[0].coord[4])
    assert c_oxt_distance >= 1.0


def test_save_structure_cif_skips_invalid_terminal_anchor_geometry(
    monkeypatch, tmp_path
):
    atom_array = _make_terminal_oxt_atom_array()
    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    pred_coordinate[3] = torch.tensor([50.0, 50.0, 50.0])
    pred_coordinate[4] = torch.tensor([100.0, 100.0, 100.0])
    saved = []

    monkeypatch.setattr(
        data_utils,
        "save_atoms_to_cif",
        lambda _path, output, _types, _id: saved.append(output.copy()),
    )

    data_utils.save_structure_cif(
        atom_array=atom_array,
        pred_coordinate=pred_coordinate,
        output_fpath=str(tmp_path / "model.cif"),
        entity_poly_type={"1": "polypeptide(L)"},
        pdb_id="test",
    )

    np.testing.assert_allclose(saved[0].coord, pred_coordinate.numpy(), atol=1e-6)


def test_save_structure_cif_repairs_nan_terminal_oxt(monkeypatch, tmp_path):
    atom_array = _make_terminal_oxt_atom_array()
    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    pred_coordinate[4] = torch.nan
    saved = []

    monkeypatch.setattr(
        data_utils,
        "save_atoms_to_cif",
        lambda _path, output, _types, _id: saved.append(output.copy()),
    )

    data_utils.save_structure_cif(
        atom_array=atom_array,
        pred_coordinate=pred_coordinate,
        output_fpath=str(tmp_path / "model.cif"),
        entity_poly_type={"1": "polypeptide(L)"},
        pdb_id="test",
    )

    assert np.all(np.isfinite(saved[0].coord[4]))


def test_save_structure_cif_repairs_each_protein_chain(monkeypatch, tmp_path):
    atom_array = _make_terminal_oxt_atom_array()
    second_chain = _make_terminal_oxt_atom_array()
    second_chain.chain_id[:] = "B"
    second_chain.label_asym_id[:] = "B"
    atom_array += second_chain
    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    pred_coordinate[[4, 9]] = pred_coordinate.new_tensor([100.0, 100.0, 100.0])
    saved = []

    monkeypatch.setattr(
        data_utils,
        "save_atoms_to_cif",
        lambda _path, output, _types, _id: saved.append(output.copy()),
    )

    data_utils.save_structure_cif(
        atom_array=atom_array,
        pred_coordinate=pred_coordinate,
        output_fpath=str(tmp_path / "model.cif"),
        entity_poly_type={"1": "polypeptide(L)"},
        pdb_id="test",
    )

    for carbon_index, oxt_index in ((2, 4), (7, 9)):
        c_oxt_distance = np.linalg.norm(
            saved[0].coord[carbon_index] - saved[0].coord[oxt_index]
        )
        assert 1.0 <= c_oxt_distance <= 1.7


@pytest.mark.parametrize("externally_bonded_atom_name", ["C", "O", "OXT"])
def test_save_structure_cif_skips_externally_bonded_terminal_carboxyl(
    monkeypatch, tmp_path, externally_bonded_atom_name
):
    atom_array = _make_terminal_oxt_atom_array(
        externally_bonded_atom_name=externally_bonded_atom_name
    )
    pred_coordinate = torch.tensor(atom_array.ref_pos + [10.0, 20.0, 30.0])
    pred_coordinate[4] = torch.tensor([100.0, 100.0, 100.0])
    saved = []

    monkeypatch.setattr(
        data_utils,
        "save_atoms_to_cif",
        lambda _path, output, _types, _id: saved.append(output.copy()),
    )

    data_utils.save_structure_cif(
        atom_array=atom_array,
        pred_coordinate=pred_coordinate,
        output_fpath=str(tmp_path / "model.cif"),
        entity_poly_type={"1": "polypeptide(L)"},
        pdb_id="test",
    )

    np.testing.assert_allclose(saved[0].coord, pred_coordinate.numpy(), atol=1e-6)


def _save_and_capture(
    monkeypatch,
    tmp_path,
    atom_array: AtomArray,
    pred_coordinate: torch.Tensor,
    filename: str = "model.cif",
) -> AtomArray:
    saved: list[AtomArray] = []
    monkeypatch.setattr(
        data_utils,
        "save_atoms_to_cif",
        lambda _path, output, _types, _id: saved.append(output.copy()),
    )
    data_utils.save_structure_cif(
        atom_array=atom_array,
        pred_coordinate=pred_coordinate,
        output_fpath=str(tmp_path / filename),
        entity_poly_type={"1": "polypeptide(L)"},
        pdb_id="test",
    )
    assert len(saved) == 1
    return saved[0]


def test_save_structure_cif_repairs_detached_terminal_o(monkeypatch, tmp_path):
    atom_array = _make_terminal_oxt_atom_array()
    original_atom_array_coord = atom_array.coord.copy()
    rotation = np.array(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    transformed_ref_pos = atom_array.ref_pos @ rotation.T + [10.0, 20.0, 30.0]
    pred_coordinate = torch.tensor(transformed_ref_pos)
    pred_coordinate[3] = torch.tensor([100.0, 100.0, 100.0])
    original_pred_coordinate = pred_coordinate.clone()

    saved = _save_and_capture(monkeypatch, tmp_path, atom_array, pred_coordinate)

    np.testing.assert_allclose(saved.coord[3], transformed_ref_pos[3], atol=1e-6)
    np.testing.assert_allclose(
        saved.coord[[0, 1, 2, 4]], transformed_ref_pos[[0, 1, 2, 4]], atol=1e-6
    )
    torch.testing.assert_close(pred_coordinate, original_pred_coordinate)
    assert np.array_equal(atom_array.coord, original_atom_array_coord)


@pytest.mark.parametrize(
    "offset",
    [
        [-1.9, 0.0, 0.0],  # stretched C-O (> 1.7 A)
        [-1.6, 0.0, 0.0],  # stretched C-O in (1.5, 1.7] (C-O upper bound 1.5 A)
        [0.35, 0.80, 0.0],  # compressed C-O (0.87 A < 1.0 A) with O..OXT >= 1.8 A
    ],
)
def test_save_structure_cif_repairs_stretched_or_compressed_terminal_o(
    monkeypatch, tmp_path, offset
):
    atom_array = _make_terminal_oxt_atom_array()
    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    pred_coordinate[3] = pred_coordinate[2] + pred_coordinate.new_tensor(offset)

    saved = _save_and_capture(monkeypatch, tmp_path, atom_array, pred_coordinate)

    c_o_distance = np.linalg.norm(saved.coord[2] - saved.coord[3])
    o_oxt_distance = np.linalg.norm(saved.coord[3] - saved.coord[4])
    assert 1.0 <= c_o_distance <= 1.5
    assert o_oxt_distance >= 1.8


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_save_structure_cif_repairs_nonfinite_terminal_o(
    monkeypatch, tmp_path, bad_value
):
    atom_array = _make_terminal_oxt_atom_array()
    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    pred_coordinate[3] = bad_value

    saved = _save_and_capture(monkeypatch, tmp_path, atom_array, pred_coordinate)

    assert np.all(np.isfinite(saved.coord[3]))
    c_o_distance = np.linalg.norm(saved.coord[2] - saved.coord[3])
    o_oxt_distance = np.linalg.norm(saved.coord[3] - saved.coord[4])
    assert 1.0 <= c_o_distance <= 1.5
    assert o_oxt_distance >= 1.8


def test_save_structure_cif_repairs_detached_terminal_o_under_3d_so3_rotation(
    monkeypatch, tmp_path
):
    atom_array = _make_terminal_oxt_atom_array()
    # Slightly non-planar reference carboxyl so 3rd basis axis handedness is tested
    ref_pos = atom_array.ref_pos.copy()
    ref_pos[3] = [0.5, 1.15, 0.08]
    ref_pos[4] = [0.5, -1.15, -0.05]
    atom_array.ref_pos[:] = ref_pos

    q, _ = np.linalg.qr(
        np.array(
            [[1.2, -0.7, 0.4], [0.5, 1.1, -0.8], [-0.3, 0.6, 1.3]],
            dtype=np.float64,
        )
    )
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    rotation = q.astype(np.float32)

    transformed_ref_pos = ref_pos @ rotation.T + np.array(
        [7.0, -4.0, 11.0], dtype=np.float32
    )
    pred_coordinate = torch.tensor(transformed_ref_pos)
    pred_coordinate[3] = torch.tensor([-50.0, 25.0, 80.0])

    saved = _save_and_capture(monkeypatch, tmp_path, atom_array, pred_coordinate)

    np.testing.assert_allclose(saved.coord[3], transformed_ref_pos[3], atol=1e-5)


def test_save_structure_cif_falls_back_to_oxt_anchor_when_o_anchor_is_collinear(
    monkeypatch, tmp_path
):
    atom_array = _make_terminal_oxt_atom_array()
    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    # O has valid C-O=1.25 A but is collinear with CA-C and clashes with valid OXT
    pred_coordinate[3] = pred_coordinate[2] + pred_coordinate.new_tensor(
        [1.25, 0.0, 0.0]
    )

    saved = _save_and_capture(monkeypatch, tmp_path, atom_array, pred_coordinate)

    c_o = np.linalg.norm(saved.coord[2] - saved.coord[3])
    o_oxt = np.linalg.norm(saved.coord[3] - saved.coord[4])
    assert 1.0 <= c_o <= 1.5
    assert o_oxt >= 1.8
    np.testing.assert_allclose(saved.coord[4], pred_coordinate[4].numpy(), atol=1e-6)


def test_save_structure_cif_skips_obtuse_anchor_causing_post_rebuild_clash(
    monkeypatch, tmp_path, caplog
):
    atom_array = _make_terminal_oxt_atom_array()
    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    # Valid C-OXT=1.25 A at 165 deg from CA-C -> rebuilt O would land < 1.8 A away
    angle = np.deg2rad(165.0)
    pred_coordinate[4] = pred_coordinate[2] + pred_coordinate.new_tensor(
        [-1.25 * float(np.cos(angle)), -1.25 * float(np.sin(angle)), 0.0]
    )
    pred_coordinate[3] = torch.tensor([100.0, 100.0, 100.0])

    with caplog.at_level("WARNING"):
        saved = _save_and_capture(monkeypatch, tmp_path, atom_array, pred_coordinate)

    np.testing.assert_allclose(saved.coord, pred_coordinate.numpy(), atol=1e-6)
    assert "could not be reconstructed" in caplog.text


def test_save_structure_cif_skips_detached_o_when_ref_c_o_invalid(
    monkeypatch, tmp_path, caplog
):
    atom_array = _make_terminal_oxt_atom_array()
    bad_ref = atom_array.ref_pos.copy()
    bad_ref[3] = [1.8, 1.15, 0.0]  # ref C-O > 1.5 A
    atom_array.ref_pos[:] = bad_ref

    pred_coordinate = torch.tensor(atom_array.coord + [3.0, 2.0, 1.0])
    pred_coordinate[3] = torch.tensor([100.0, 100.0, 100.0])

    with caplog.at_level("WARNING"):
        saved = _save_and_capture(monkeypatch, tmp_path, atom_array, pred_coordinate)

    np.testing.assert_allclose(saved.coord, pred_coordinate.numpy(), atol=1e-6)
    assert "could not be reconstructed" in caplog.text


def test_save_structure_cif_repairs_mixed_o_and_oxt_across_chains(
    monkeypatch, tmp_path, caplog
):
    atom_array = _make_terminal_oxt_atom_array()
    second_chain = _make_terminal_oxt_atom_array()
    second_chain.chain_id[:] = "B"
    second_chain.label_asym_id[:] = "B"
    atom_array += second_chain

    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    # Chain A: detached O (idx 3); Chain B: detached OXT (idx 9)
    pred_coordinate[3] = torch.tensor([100.0, 100.0, 100.0])
    pred_coordinate[9] = torch.tensor([-100.0, -100.0, -100.0])

    with caplog.at_level("WARNING"):
        saved = _save_and_capture(monkeypatch, tmp_path, atom_array, pred_coordinate)

    for c_idx, o_idx, oxt_idx in ((2, 3, 4), (7, 8, 9)):
        c_o = np.linalg.norm(saved.coord[c_idx] - saved.coord[o_idx])
        c_oxt = np.linalg.norm(saved.coord[c_idx] - saved.coord[oxt_idx])
        o_oxt = np.linalg.norm(saved.coord[o_idx] - saved.coord[oxt_idx])
        assert 1.0 <= c_o <= 1.5
        assert 1.0 <= c_oxt <= 1.7
        assert o_oxt >= 1.8
    # Valid anchor oxygens (A:OXT at idx 4, B:O at idx 8) remain untouched
    np.testing.assert_allclose(saved.coord[4], pred_coordinate[4].numpy(), atol=1e-6)
    np.testing.assert_allclose(saved.coord[8], pred_coordinate[8].numpy(), atol=1e-6)
    assert "Rebuilt 2 invalid terminal carboxyl oxygen coordinate(s)" in caplog.text


def test_save_structure_cif_terminal_oxygen_repair_is_idempotent(monkeypatch, tmp_path):
    atom_array = _make_terminal_oxt_atom_array()
    # Asymmetric neutral -COOH CCD-like ref_pos (C-O ~1.24 A, C-OXT ~1.39 A)
    ref_pos = atom_array.ref_pos.copy()
    ref_pos[3] = [0.62, 1.074, 0.0]
    ref_pos[4] = [0.695, -1.204, 0.0]
    atom_array.ref_pos[:] = ref_pos

    pred_coordinate = torch.tensor(ref_pos + [5.0, -2.0, 1.0])
    pred_coordinate[3] = torch.tensor([40.0, -30.0, 20.0])

    first = _save_and_capture(
        monkeypatch, tmp_path, atom_array, pred_coordinate, "model1.cif"
    )
    # Confirm pass 1 actually repaired terminal O before asserting idempotency
    assert 1.0 <= np.linalg.norm(first.coord[2] - first.coord[3]) <= 1.5
    assert np.linalg.norm(first.coord[3] - first.coord[4]) >= 1.8

    second = _save_and_capture(
        monkeypatch, tmp_path, atom_array, torch.tensor(first.coord), "model2.cif"
    )
    assert np.array_equal(first.coord, second.coord)


def test_save_structure_cif_skips_detached_o_when_c_ca_invalid(
    monkeypatch, tmp_path, caplog
):
    atom_array = _make_terminal_oxt_atom_array()
    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    pred_coordinate[1] = pred_coordinate[2] + pred_coordinate.new_tensor(
        [-3.0, 0.0, 0.0]
    )
    pred_coordinate[3] = torch.tensor([100.0, 100.0, 100.0])

    with caplog.at_level("WARNING"):
        saved = _save_and_capture(monkeypatch, tmp_path, atom_array, pred_coordinate)

    np.testing.assert_allclose(saved.coord, pred_coordinate.numpy(), atol=1e-6)
    assert "C-CA/C-O/C-OXT distances are invalid" in caplog.text


@pytest.mark.parametrize("nan_atom_index", [1, 2])
def test_save_structure_cif_skips_detached_o_when_c_or_ca_nan(
    monkeypatch, tmp_path, caplog, nan_atom_index
):
    atom_array = _make_terminal_oxt_atom_array()
    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    pred_coordinate[nan_atom_index] = torch.nan
    pred_coordinate[3] = torch.tensor([100.0, 100.0, 100.0])

    with caplog.at_level("WARNING"):
        saved = _save_and_capture(monkeypatch, tmp_path, atom_array, pred_coordinate)

    np.testing.assert_allclose(
        saved.coord, pred_coordinate.numpy(), atol=1e-6, equal_nan=True
    )
    assert "C/CA coordinates are not finite" in caplog.text


def test_save_structure_cif_skips_detached_o_when_oxt_anchor_is_collinear(
    monkeypatch, tmp_path, caplog
):
    atom_array = _make_terminal_oxt_atom_array()
    pred_coordinate = torch.tensor(atom_array.ref_pos + [3.0, 2.0, 1.0])
    # Place OXT strictly collinear with CA-C (valid C-OXT=1.25 A, degenerate frame)
    pred_coordinate[4] = pred_coordinate[2] + pred_coordinate.new_tensor(
        [1.25, 0.0, 0.0]
    )
    pred_coordinate[3] = torch.tensor([100.0, 100.0, 100.0])

    with caplog.at_level("WARNING"):
        saved = _save_and_capture(monkeypatch, tmp_path, atom_array, pred_coordinate)

    np.testing.assert_allclose(saved.coord, pred_coordinate.numpy(), atol=1e-6)
    assert "could not be reconstructed" in caplog.text


@pytest.mark.parametrize("externally_bonded_atom_name", ["C", "O", "OXT"])
def test_save_structure_cif_skips_externally_bonded_terminal_carboxyl_with_detached_o(
    monkeypatch, tmp_path, externally_bonded_atom_name
):
    atom_array = _make_terminal_oxt_atom_array(
        externally_bonded_atom_name=externally_bonded_atom_name
    )
    pred_coordinate = torch.tensor(atom_array.ref_pos + [10.0, 20.0, 30.0])
    pred_coordinate[3] = torch.tensor([100.0, 100.0, 100.0])

    saved = _save_and_capture(monkeypatch, tmp_path, atom_array, pred_coordinate)

    np.testing.assert_allclose(saved.coord, pred_coordinate.numpy(), atol=1e-6)


def test_save_structure_cif_does_not_modify_non_terminal_residue_o(
    monkeypatch, tmp_path
):
    res1 = _make_terminal_oxt_atom_array()
    # Internal residue 1 has only N, CA, C, O (no OXT)
    res1 = res1[:4]
    res1.res_id[:] = 1
    res2 = _make_terminal_oxt_atom_array()
    res2.res_id[:] = 2
    res2.coord = res2.coord + [5.0, 0.0, 0.0]
    res2.ref_pos = res2.ref_pos + [5.0, 0.0, 0.0]
    atom_array = res1 + res2

    pred_coordinate = torch.tensor(atom_array.coord.copy())
    # Detach O on non-terminal residue 1 while terminal residue 2 is valid
    pred_coordinate[3] = torch.tensor([50.0, 50.0, 50.0])

    saved = _save_and_capture(monkeypatch, tmp_path, atom_array, pred_coordinate)

    assert np.array_equal(saved.coord, pred_coordinate.numpy())
