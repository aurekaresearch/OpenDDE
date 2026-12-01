"""Checkpoint I/O helpers for OpenDDE inference and finetuning."""

from __future__ import annotations

from os import PathLike
from typing import Any, Mapping

import torch

CHECKPOINT_FORMAT_VERSION = 2
CHECKPOINT_WEIGHT_SETS = frozenset({"raw", "ema"})


def load_checkpoint_file(path: str | PathLike[str]) -> dict[str, Any]:
    """Read a checkpoint and validate its outer container."""
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    if not isinstance(checkpoint, Mapping):
        raise ValueError("checkpoint must be a mapping")
    checkpoint = dict(checkpoint)
    format_version = checkpoint.get("format_version")
    if format_version is not None and format_version != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            "unsupported checkpoint format_version: "
            f"expected {CHECKPOINT_FORMAT_VERSION}, got {format_version!r}"
        )
    if not isinstance(checkpoint.get("model"), Mapping):
        raise ValueError("checkpoint must contain a mapping under the 'model' key")
    return checkpoint


def is_versioned_checkpoint(checkpoint: Mapping[str, Any]) -> bool:
    return checkpoint.get("format_version") == CHECKPOINT_FORMAT_VERSION


def select_model_state(
    checkpoint: Mapping[str, Any],
    *,
    weights: str,
) -> Mapping[str, torch.Tensor]:
    """Select raw or EMA weights, treating an unversioned file as one weight set."""
    if weights not in CHECKPOINT_WEIGHT_SETS:
        allowed = ", ".join(sorted(CHECKPOINT_WEIGHT_SETS))
        raise ValueError(
            f"checkpoint_weights must be one of: {allowed}; got {weights!r}"
        )
    if not is_versioned_checkpoint(checkpoint):
        return checkpoint["model"]
    key = "model" if weights == "raw" else "ema_model"
    state = checkpoint.get(key)
    if not isinstance(state, Mapping):
        raise ValueError(
            f"checkpoint does not contain the requested {weights!r} weight set"
        )
    return state
