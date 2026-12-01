"""Backbone atom specifications for unknown polymer residues (UNK / N / DN)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from opendde.data.constants import RES_ATOMS_DICT

BACKBONE_ATOM_NAMES = ("N", "CA", "C", "O")
BACKBONE_ELEMENTS = ("N", "C", "C", "O")
BACKBONE_TOKATOM_INDICES = (0, 1, 2, 3)

# Fixed, centred, non-collinear idealized peptide-backbone reference.
_GENERIC_BACKBONE_REFERENCE = np.asarray(
    [
        [-1.458, 0.000, 0.000],
        [0.000, 0.000, 0.000],
        [0.551, 1.424, 0.000],
        [0.014, 2.501, 0.000],
    ],
    dtype=np.float32,
)
GENERIC_BACKBONE_REFERENCE = (
    _GENERIC_BACKBONE_REFERENCE - _GENERIC_BACKBONE_REFERENCE.mean(axis=0)
)


# Centred CCD ideal coordinates (components.cif, data_N / data_DN), in atom-name order.
_RNA_BACKBONE_NAMES = (
    "P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'",
)  # fmt: skip
_DNA_BACKBONE_NAMES = tuple(name for name in _RNA_BACKBONE_NAMES if name != "O2'")
_RNA_BACKBONE_REFERENCE = np.asarray(
    [
        [3.474, -0.068, 0.000],
        [3.591, -0.575, 1.385],
        [3.916, 1.480, -0.044],
        [1.948, -0.205, -0.494],
        [0.846, 0.357, 0.220],
        [-0.456, 0.043, -0.521],
        [-0.708, -1.371, -0.488],
        [-1.639, 0.735, 0.183],
        [-2.288, 1.645, -0.708],
        [-2.591, -0.427, 0.558],
        [-3.954, -0.067, 0.326],
        [-2.139, -1.543, -0.418],
    ],
    dtype=np.float32,
)
_DNA_BACKBONE_REFERENCE = np.asarray(
    [
        [3.087, -0.053, -0.045],
        [3.231, -0.634, 1.309],
        [3.505, 1.501, -0.009],
        [1.557, -0.187, -0.527],
        [0.455, 0.317, 0.231],
        [-0.851, 0.023, -0.510],
        [-1.078, -1.390, -0.553],
        [-2.036, 0.665, 0.243],
        [-2.436, 1.885, -0.383],
        [-3.141, -0.418, 0.101],
        [-2.291, -1.713, 0.146],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class LocalBackboneSpec:
    """Backbone atoms kept for an unknown residue of one polymer mol_type."""

    res_name: str
    atom_names: tuple[str, ...]
    elements: tuple[str, ...]
    tokatom_idx: tuple[int, ...]
    reference: np.ndarray
    rep_name: str


def _nucleic_spec(
    res_name: str, atom_names: tuple[str, ...], reference: np.ndarray
) -> LocalBackboneSpec:
    return LocalBackboneSpec(
        res_name=res_name,
        atom_names=atom_names,
        elements=tuple(name[0] for name in atom_names),
        tokatom_idx=tuple(RES_ATOMS_DICT[res_name][name] for name in atom_names),
        reference=reference,
        rep_name="C1'",
    )


LOCAL_BACKBONE_SPEC = {
    "protein": LocalBackboneSpec(
        res_name="UNK",
        atom_names=BACKBONE_ATOM_NAMES,
        elements=BACKBONE_ELEMENTS,
        tokatom_idx=BACKBONE_TOKATOM_INDICES,
        reference=GENERIC_BACKBONE_REFERENCE,
        rep_name="CA",
    ),
    "rna": _nucleic_spec("N", _RNA_BACKBONE_NAMES, _RNA_BACKBONE_REFERENCE),
    "dna": _nucleic_spec("DN", _DNA_BACKBONE_NAMES, _DNA_BACKBONE_REFERENCE),
}
