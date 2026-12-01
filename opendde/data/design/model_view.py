"""Backbone and feature sanitization for unknown polymer residues (UNK / N / DN)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from biotite.structure import AtomArray, get_residue_starts

from opendde.data.constants import GAP, PRO_STD_RESIDUES
from opendde.data.design.target_schema import LOCAL_BACKBONE_SPEC, LocalBackboneSpec


def _named_atom_indices(
    atom_array: AtomArray,
    atom_indices: np.ndarray,
    spec: LocalBackboneSpec,
    label: str,
) -> list[int]:
    """Return the spec atoms of one residue in spec order, matched by atom name."""
    atom_names = atom_array.atom_name[atom_indices].astype(str)
    named_indices: list[int] = []
    for atom_name in spec.atom_names:
        matching = atom_indices[atom_names == atom_name]
        if matching.size != 1:
            raise ValueError(f"{label} must contain exactly one {atom_name} atom.")
        named_indices.append(int(matching[0]))
    return named_indices


def _token_mol_type(atom_array: AtomArray, token_atom_indices: np.ndarray) -> str:
    return str(atom_array.mol_type[token_atom_indices[0]])


def _sanitize_backbone_residue(
    model_atom_array: AtomArray,
    model_atom_indices: list[int],
    mol_type: str,
) -> None:
    """Sanitize one unknown residue whose ``model_atom_indices`` are in spec order."""
    spec = LOCAL_BACKBONE_SPEC[mol_type]
    model_atom_array.res_name[model_atom_indices] = spec.res_name
    model_atom_array.cano_seq_resname[model_atom_indices] = spec.res_name
    model_atom_array.element[model_atom_indices] = np.asarray(spec.elements)
    model_atom_array.hetero[model_atom_indices] = False
    model_atom_array.ref_pos[model_atom_indices] = spec.reference
    model_atom_array.ref_mask[model_atom_indices] = 1
    model_atom_array.ref_charge[model_atom_indices] = 0
    model_atom_array.tokatom_idx[model_atom_indices] = np.asarray(spec.tokatom_idx)
    if "res_perm" in model_atom_array._annot:
        model_atom_array.res_perm[model_atom_indices] = np.asarray(
            [str(index) for index in range(len(spec.atom_names))]
        )
    if "modified_res_mask" in model_atom_array._annot:
        model_atom_array.modified_res_mask[model_atom_indices] = 0
    rep_mask = np.zeros(len(spec.atom_names), dtype=np.int64)
    rep_mask[spec.atom_names.index(spec.rep_name)] = 1
    for annotation in (
        "centre_atom_mask",
        "distogram_rep_atom_mask",
        "plddt_m_rep_atom_mask",
        "pae_rep_atom_mask",
    ):
        if annotation in model_atom_array._annot:
            getattr(model_atom_array, annotation)[model_atom_indices] = rep_mask


_UNKNOWN_RES_MOL_TYPE = {
    spec.res_name: mol_type for mol_type, spec in LOCAL_BACKBONE_SPEC.items()
}


def sanitize_unknown_residue_atoms(atom_array: AtomArray) -> AtomArray:
    """Reduce UNK / N / DN residues to their backbone atoms and generic identity."""
    res_starts = np.append(get_residue_starts(atom_array), len(atom_array))
    order: list[int] = []
    sanitized: list[tuple[list[int], str]] = []
    for start, stop in zip(res_starts[:-1], res_starts[1:]):
        atom_indices = np.arange(start, stop)
        mol_type = _UNKNOWN_RES_MOL_TYPE.get(str(atom_array.res_name[start]))
        if mol_type is None or _token_mol_type(atom_array, atom_indices) != mol_type:
            order.extend(atom_indices.tolist())
            continue
        named = _named_atom_indices(
            atom_array,
            atom_indices,
            LOCAL_BACKBONE_SPEC[mol_type],
            f"Residue {atom_array.res_id[start]} ({atom_array.res_name[start]})",
        )
        sanitized.append((list(range(len(order), len(order) + len(named))), mol_type))
        order.extend(named)
    if not sanitized:
        return atom_array
    atom_array = atom_array[np.asarray(order, dtype=np.int64)]
    for model_indices, mol_type in sanitized:
        _sanitize_backbone_residue(atom_array, model_indices, mol_type)
    return atom_array


def sanitize_masked_external_features(
    features: dict[str, Any],
    masked_token_mask: torch.Tensor,
    unknown_token_id: torch.Tensor,
) -> None:
    """Clear MSA and template identity at unknown residue positions."""
    masked_token_mask = masked_token_mask.bool()
    if masked_token_mask.ndim != 1:
        raise ValueError("masked token mask must be one-dimensional")
    n_token = masked_token_mask.numel()
    if not masked_token_mask.any():
        raise ValueError("masked token mask requires at least one masked token")

    msa = features["msa"]
    if msa.ndim != 2 or msa.shape[1] != n_token:
        raise ValueError("MSA does not match the model token space")
    profile = features["profile"]
    expected_profile_shape = (n_token, GAP["-"] + 1)
    if tuple(profile.shape) != expected_profile_shape:
        raise ValueError("profile does not match the model token space")

    msa_mask = features.get("msa_mask")
    if msa_mask is None:
        profile_weight = torch.ones_like(msa, dtype=torch.float32)
    else:
        if msa_mask.shape != msa.shape:
            raise ValueError("msa_mask must match msa")
        profile_weight = msa_mask.to(dtype=torch.float32)

    msa = msa.clone()
    msa[:, masked_token_mask] = GAP["-"]
    msa[0, masked_token_mask] = unknown_token_id[masked_token_mask].to(msa.dtype)
    features["msa"] = msa

    masked_msa = msa[:, masked_token_mask]
    masked_profile_weight = profile_weight[:, masked_token_mask]
    one_hot_msa = torch.nn.functional.one_hot(
        masked_msa.long(), num_classes=GAP["-"] + 1
    ).to(dtype=torch.float32)
    profile_count = (one_hot_msa * masked_profile_weight.unsqueeze(-1)).sum(dim=0)
    profile_denominator = masked_profile_weight.sum(dim=0).clamp_min(1.0).unsqueeze(-1)
    profile = profile.clone()
    profile[masked_token_mask] = (profile_count / profile_denominator).to(
        dtype=profile.dtype
    )
    features["profile"] = profile

    for name in ("has_deletion", "deletion_value"):
        value = features.get(name)
        if value is not None:
            value = value.clone()
            value[:, masked_token_mask] = 0
            features[name] = value
    deletion_mean = features.get("deletion_mean")
    if deletion_mean is not None:
        deletion_mean = deletion_mean.clone()
        deletion_mean[masked_token_mask] = 0
        features["deletion_mean"] = deletion_mean

    for name in ("template_restype", "template_aatype"):
        value = features.get(name)
        if value is not None:
            value = value.clone()
            value[
                :, masked_token_mask & (unknown_token_id == PRO_STD_RESIDUES["UNK"])
            ] = PRO_STD_RESIDUES["UNK"]
            features[name] = value
    for name in (
        "template_all_atom_mask",
        "template_all_atom_positions",
        "template_atom_mask",
        "template_atom_positions",
    ):
        value = features.get(name)
        if value is not None:
            value = value.clone()
            value[:, masked_token_mask] = 0
            features[name] = value
    for name in (
        "template_pseudo_beta_mask",
        "template_backbone_frame_mask",
        "template_distogram",
        "template_unit_vector",
    ):
        value = features.get(name)
        if value is not None:
            value = value.clone()
            value[:, masked_token_mask, ...] = 0
            value[:, :, masked_token_mask, ...] = 0
            features[name] = value
    template_token_mask = features.get("template_token_mask")
    if template_token_mask is not None:
        template_token_mask = template_token_mask.clone()
        template_token_mask[:, masked_token_mask] = False
        features["template_token_mask"] = template_token_mask
