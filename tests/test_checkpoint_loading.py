# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
import pytest
import torch

from opendde.utils.checkpoint import (
    CHECKPOINT_FORMAT_VERSION,
    load_checkpoint_file,
    select_model_state,
)
from runner.inference import inference_model_state


def test_versioned_checkpoint_selects_raw_and_ema_weight_sets(tmp_path):
    model = torch.nn.Linear(2, 3)
    ema_state = {
        key: torch.full_like(value, 7.0) for key, value in model.state_dict().items()
    }
    path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "format_version": CHECKPOINT_FORMAT_VERSION,
            "model": model.state_dict(),
            "ema_model": ema_state,
        },
        path,
    )

    checkpoint = load_checkpoint_file(path)

    assert checkpoint["format_version"] == CHECKPOINT_FORMAT_VERSION
    assert select_model_state(checkpoint, weights="raw") is checkpoint["model"]
    assert select_model_state(checkpoint, weights="ema") is checkpoint["ema_model"]
    torch.testing.assert_close(
        select_model_state(checkpoint, weights="ema")["weight"],
        ema_state["weight"],
    )


def test_unversioned_checkpoint_is_one_weight_set(tmp_path):
    model = torch.nn.Linear(2, 3)
    path = tmp_path / "released.pt"
    torch.save({"model": model.state_dict()}, path)
    checkpoint = load_checkpoint_file(path)

    assert select_model_state(checkpoint, weights="raw") is checkpoint["model"]
    assert select_model_state(checkpoint, weights="ema") is checkpoint["model"]


def test_select_model_state_rejects_unknown_weight_set():
    with pytest.raises(ValueError, match="checkpoint_weights"):
        select_model_state({"model": {}}, weights="average")


def test_inference_state_uses_ema_and_drops_optional_modules():
    raw, ema = torch.zeros(1), torch.ones(1)
    checkpoint = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model": {"module.trunk.w": raw, "module.constraint_embedder.w": raw},
        "ema_model": {
            "module.trunk.w": ema,
            "module.constraint_embedder.w": ema,
        },
    }
    assert inference_model_state(checkpoint) == {"trunk.w": ema}


def test_inference_state_of_released_checkpoint_is_its_only_weight_set():
    weights = torch.ones(1)
    assert inference_model_state({"model": {"trunk.w": weights}}) == {
        "trunk.w": weights
    }
