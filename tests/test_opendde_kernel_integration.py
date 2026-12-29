# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research

import builtins
import json
import os
import platform
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest

from runner import batch_inference, inference


def _block_opendde_kernel_import(monkeypatch):
    monkeypatch.delitem(sys.modules, "opendde_kernel", raising=False)
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "opendde_kernel" or name.startswith("opendde_kernel."):
            raise ModuleNotFoundError("No module named 'opendde_kernel'", name=name)
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def _install_fake_opendde_kernel(monkeypatch, context_factory):
    module = ModuleType("opendde_kernel")
    module.opendde_inference_context = context_factory
    monkeypatch.setitem(sys.modules, "opendde_kernel", module)
    return module


@pytest.mark.parametrize("switch", [None, "auto", "0"])
def test_missing_opendde_kernel_is_noop_unless_required(monkeypatch, switch):
    _block_opendde_kernel_import(monkeypatch)
    if switch is None:
        monkeypatch.delenv("OPENDDE_KERNEL", raising=False)
    else:
        monkeypatch.setenv("OPENDDE_KERNEL", switch)

    entered = False
    with inference.opendde_kernel_inference_context(
        SimpleNamespace(model_name="opendde_v2", device="auto")
    ):
        entered = True
    assert entered


def test_missing_opendde_kernel_raises_when_explicitly_requested(monkeypatch):
    _block_opendde_kernel_import(monkeypatch)
    monkeypatch.setenv("OPENDDE_KERNEL", "1")

    with pytest.raises(RuntimeError, match="OPENDDE_KERNEL=1"):
        with inference.opendde_kernel_inference_context(
            SimpleNamespace(model_name="opendde_v2", device="auto")
        ):
            pytest.fail("must not enter inference when OPENDDE_KERNEL=1 is missing")


def test_installed_opendde_kernel_auto_activates_for_v2(monkeypatch):
    events = []

    @contextmanager
    def fake_context(configs):
        events.append(("enter", configs.model_name))
        try:
            yield
        finally:
            events.append(("exit", configs.model_name))

    _install_fake_opendde_kernel(monkeypatch, fake_context)
    monkeypatch.delenv("OPENDDE_KERNEL", raising=False)

    cfg = SimpleNamespace(model_name="opendde_v2", device="cuda")
    with inference.opendde_kernel_inference_context(cfg):
        events.append(("body", cfg.model_name))

    assert events == [
        ("enter", "opendde_v2"),
        ("body", "opendde_v2"),
        ("exit", "opendde_v2"),
    ]


@pytest.mark.parametrize(
    "machine,world_size,fallback,profile",
    [
        ("aarch64", "1", "torch", None),
        ("aarch64", "2", "torch", "baseline"),
        ("x86_64", "2", None, None),
    ],
)
def test_kernel_arm64_defaults_are_scoped(
    monkeypatch, machine, world_size, fallback, profile
):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setenv("WORLD_SIZE", world_size)
    monkeypatch.setenv("OPENDDE_KERNEL", "auto")
    monkeypatch.delenv("LIFERNEL_FALLBACK_BACKEND", raising=False)
    monkeypatch.delenv("LIFERNEL_CP_INFERENCE_PROFILE", raising=False)

    @contextmanager
    def fake_context(_configs):
        assert os.getenv("LIFERNEL_FALLBACK_BACKEND") == fallback
        assert os.getenv("LIFERNEL_CP_INFERENCE_PROFILE") == profile
        yield

    _install_fake_opendde_kernel(monkeypatch, fake_context)
    cfg = SimpleNamespace(model_name="opendde_v2", device="auto")
    with inference.opendde_kernel_inference_context(cfg):
        pass
    assert "LIFERNEL_FALLBACK_BACKEND" not in os.environ
    assert "LIFERNEL_CP_INFERENCE_PROFILE" not in os.environ


def test_installed_opendde_kernel_delegates_disable_flag(monkeypatch):
    called = []

    @contextmanager
    def fake_context(configs):
        called.append(configs)
        yield

    _install_fake_opendde_kernel(monkeypatch, fake_context)
    monkeypatch.setenv("OPENDDE_KERNEL", "0")

    cfg = SimpleNamespace(model_name="opendde_v2", device="cuda")
    with inference.opendde_kernel_inference_context(cfg):
        pass

    assert called == [cfg]


def test_opendde_v1_skips_auto_activation_and_rejects_strict_flag(monkeypatch):
    called = []

    @contextmanager
    def fake_context(configs):
        called.append(configs)
        yield

    _install_fake_opendde_kernel(monkeypatch, fake_context)
    cfg = SimpleNamespace(model_name="opendde_v1", device="cuda")

    monkeypatch.setenv("OPENDDE_KERNEL", "auto")
    with inference.opendde_kernel_inference_context(cfg):
        pass
    assert called == []

    monkeypatch.setenv("OPENDDE_KERNEL", "1")
    with pytest.raises(RuntimeError, match="opendde_v1"):
        with inference.opendde_kernel_inference_context(cfg):
            pytest.fail("strict OPENDDE_KERNEL=1 must reject opendde_v1")


def test_installed_opendde_kernel_runtime_errors_propagate(monkeypatch):
    @contextmanager
    def failing_context(_configs):
        raise RuntimeError("preflight failed")
        yield

    _install_fake_opendde_kernel(monkeypatch, failing_context)
    monkeypatch.delenv("OPENDDE_KERNEL", raising=False)

    with pytest.raises(RuntimeError, match="preflight failed"):
        with inference.opendde_kernel_inference_context(
            SimpleNamespace(model_name="opendde_v2", device="cuda")
        ):
            pass


def test_inference_main_enters_kernel_context_before_sharding_and_runner(
    monkeypatch, tmp_path
):
    events = []
    input_json = tmp_path / "jobs.json"
    input_json.write_text(
        json.dumps([{"name": "job0", "sequences": []}]), encoding="utf-8"
    )

    @contextmanager
    def fake_context(_configs):
        events.append("kernel_enter")
        old_rank = inference.DIST_WRAPPER.rank
        old_world = inference.DIST_WRAPPER.world_size
        # Simulate CP remapping rank 1 of world 2 -> DP rank 0 of DP world 1
        inference.DIST_WRAPPER.rank = 0
        inference.DIST_WRAPPER.world_size = 1
        try:
            yield
        finally:
            inference.DIST_WRAPPER.rank = old_rank
            inference.DIST_WRAPPER.world_size = old_world
            events.append("kernel_exit")

    class FakeRunner:
        def __init__(self, _configs):
            events.append("runner_init")

        def run_jobs(self, jobs):
            events.append(("run_jobs", [job["name"] for job in jobs]))

    _install_fake_opendde_kernel(monkeypatch, fake_context)
    monkeypatch.delenv("OPENDDE_KERNEL", raising=False)
    monkeypatch.setattr(inference.DIST_WRAPPER, "rank", 1)
    monkeypatch.setattr(inference.DIST_WRAPPER, "world_size", 2)
    monkeypatch.setattr(inference, "load_inference_jobs", lambda _p: [{"name": "job0"}])
    monkeypatch.setattr(inference, "InferenceRunner", FakeRunner)

    cfg = SimpleNamespace(
        model_name="opendde_v2", device="cuda", input_json_path=str(input_json)
    )
    inference.main(cfg)

    assert events == [
        "kernel_enter",
        "runner_init",
        ("run_jobs", ["job0"]),
        "kernel_exit",
    ]


def test_batch_inference_enters_kernel_context_before_job_sharding(
    monkeypatch, tmp_path
):
    events = []
    input_json = tmp_path / "jobs.json"
    input_json.write_text(
        json.dumps([{"name": "job0", "sequences": []}]), encoding="utf-8"
    )
    out_dir = tmp_path / "out"

    @contextmanager
    def fake_context(configs):
        events.append("kernel_enter")
        old_rank = batch_inference.DIST_WRAPPER.rank
        old_world = batch_inference.DIST_WRAPPER.world_size
        old_dump = configs.dump_dir
        batch_inference.DIST_WRAPPER.rank = 0
        batch_inference.DIST_WRAPPER.world_size = 1
        configs.dump_dir = str(tmp_path / "rank1_scratch")
        try:
            yield
        finally:
            configs.dump_dir = old_dump
            batch_inference.DIST_WRAPPER.rank = old_rank
            batch_inference.DIST_WRAPPER.world_size = old_world
            events.append("kernel_exit")

    class FakeRunner:
        def __init__(self, _configs):
            events.append("runner_init")

        def run_jobs(self, jobs):
            events.append(("run_jobs", [job["name"] for job in jobs]))

    _install_fake_opendde_kernel(monkeypatch, fake_context)
    monkeypatch.delenv("OPENDDE_KERNEL", raising=False)
    monkeypatch.setattr(batch_inference.DIST_WRAPPER, "rank", 1)
    monkeypatch.setattr(batch_inference.DIST_WRAPPER, "world_size", 2)
    monkeypatch.setattr(
        batch_inference,
        "preprocess_input",
        lambda jobs_json, **_kw: jobs_json,
    )
    monkeypatch.setattr(batch_inference, "InferenceRunner", FakeRunner)

    cfg = SimpleNamespace(
        model_name="opendde_v2",
        device="cuda",
        dump_dir=str(out_dir),
        use_msa=False,
        use_template=False,
        use_rna_msa=False,
        input_json_path="",
    )
    batch_inference.inference_jsons(str(input_json), cfg)

    assert events == [
        "kernel_enter",
        "runner_init",
        ("run_jobs", ["job0"]),
        "kernel_exit",
    ]
    assert cfg.dump_dir == str(out_dir)
