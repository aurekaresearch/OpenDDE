"""Backbone sanitization helpers for unknown polymer residues (UNK / N / DN)."""

from __future__ import annotations

from opendde.data.design.model_view import (
    sanitize_masked_external_features,
    sanitize_unknown_residue_atoms,
)

__all__ = [
    "sanitize_masked_external_features",
    "sanitize_unknown_residue_atoms",
]
