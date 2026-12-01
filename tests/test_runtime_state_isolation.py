# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
import torch


def test_seed_non_deterministic_does_not_inherit_previous_global_mode():
    from opendde.utils.seed import seed_everything

    previous_algorithms = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_cudnn = torch.backends.cudnn.deterministic
    try:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True

        seed_everything(7, deterministic=False)

        assert not torch.are_deterministic_algorithms_enabled()
        assert not torch.backends.cudnn.deterministic
    finally:
        torch.backends.cudnn.deterministic = previous_cudnn
        torch.use_deterministic_algorithms(
            previous_algorithms,
            warn_only=previous_warn_only,
        )


def test_tf32_policy_is_scoped_to_one_model_call():
    from opendde.model.opendde import _tf32_runtime_scope

    previous_matmul = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        with _tf32_runtime_scope(True):
            assert torch.backends.cuda.matmul.allow_tf32
            assert torch.backends.cudnn.allow_tf32

        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul
        torch.backends.cudnn.allow_tf32 = previous_cudnn


def test_reusing_same_ccd_paths_keeps_warm_caches(monkeypatch):
    from opendde.data.core import ccd

    components, rdkit = ccd.get_ccd_cache_paths()
    clears = []
    cached_mols = {"ATP": object()}
    monkeypatch.setattr(ccd, "_ccd_rdkit_mols", cached_mols)
    for name in (
        "biotite_load_ccd_cif",
        "get_component_atom_array",
        "get_one_letter_code",
        "get_mol_type",
        "get_ccd_ref_info",
    ):
        monkeypatch.setattr(
            getattr(ccd, name),
            "cache_clear",
            lambda name=name: clears.append(name),
        )

    ccd.set_ccd_cache_paths(components, rdkit)

    assert clears == []
    assert ccd._ccd_rdkit_mols is cached_mols


def test_to_device_does_not_mutate_the_callers_feature_tree():
    from opendde.utils.torch_utils import to_device

    tensor = torch.tensor([1.0])
    nested = {"input_feature_dict": {"feature": tensor}, "name": "sample"}

    moved = to_device(nested, torch.device("cpu"))

    assert moved is not nested
    assert moved["input_feature_dict"] is not nested["input_feature_dict"]
    assert nested == {"input_feature_dict": {"feature": tensor}, "name": "sample"}
