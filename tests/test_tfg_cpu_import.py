# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
"""Guidance must stay usable on installs without Triton (CPU and MPS wheels do not ship it)."""

import sys

import pytest
import torch

import opendde.tfg as tfg
from opendde.tfg import rigid_contact

_TRITON_MODULES = (
    "group_contact",
    "clash_field",
    "pose_search_kernel",
)


@pytest.fixture
def no_triton(monkeypatch):
    monkeypatch.setitem(sys.modules, "triton", None)
    monkeypatch.setitem(sys.modules, "triton.language", None)
    for name in _TRITON_MODULES:
        monkeypatch.delitem(sys.modules, f"opendde.tfg.{name}", raising=False)
        monkeypatch.delattr(tfg, name, raising=False)


def test_dispatch_on_cpu_never_imports_triton(no_triton):
    from opendde.tfg import rigid_core

    for core in ("auto", "on", "off", "check"):
        out = rigid_core.dispatch(
            "RIGID_CONTACT",
            "refine",
            lambda accelerated: accelerated,
            torch.zeros(1),
            core,
        )
        assert out is False
    for name in _TRITON_MODULES:
        assert f"opendde.tfg.{name}" not in sys.modules


def test_guidance_runs_on_cpu_without_triton(no_triton):
    """Refinement and search of both modes import no Triton module."""
    from tests.test_rigid_contact import system

    x, feats, _ = system(height=30.0, tilt=True)
    found = rigid_contact.search_rigid_contact(x, feats)
    rigid_contact.refine_rigid_contact(found, feats)
    for name in _TRITON_MODULES:
        assert f"opendde.tfg.{name}" not in sys.modules
