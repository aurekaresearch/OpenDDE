# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
from types import SimpleNamespace

import pytest
import torch

from opendde.config.inference import (
    apply_runtime_compatibility,
    build_inference_config,
    validate_inference_schedule,
    validate_triangle_kernel_runtime,
    validate_triangle_kernels,
)
from opendde.config.model_base import configs as configs_base
from opendde.config.schema import OpenDDEConfig
from opendde.utils.environment import CuEquivarianceRuntimeStatus


def _runtime_status(
    reason: str | None = "torch fallback",
    *,
    requires_cc7_fallback: bool = False,
) -> CuEquivarianceRuntimeStatus:
    return CuEquivarianceRuntimeStatus(
        unavailable_reason=reason,
        requires_cc7_fallback=requires_cc7_fallback,
    )


def test_build_inference_config_applies_model_specific_defaults():
    cfg = build_inference_config(model_name="opendde_v1", fill_required_with_null=True)

    assert cfg.model_name == "opendde_v1"
    assert cfg.device == "auto"
    assert cfg.c_z == 384
    assert cfg.no_bins == 96
    assert cfg.model.N_cycle == 10
    assert cfg.model.msa_module.c_m == 128
    assert cfg.model.template_embedder.n_blocks == 2
    assert cfg.sample_diffusion.N_step == 200
    assert cfg.confidence.distogram.no_bins == 96
    assert cfg.need_atom_confidence is True


def test_default_model_is_the_512_channel_opendde_v2():
    cfg = build_inference_config(fill_required_with_null=True)

    assert cfg.model_name == "opendde_v2"
    assert (cfg.c_s, cfg.c_z) == (512, 512)
    assert cfg.model.diffusion_module.c_z_pair_diffusion == 256
    assert cfg.model.N_cycle == 10


def test_legacy_config_dict_without_device_uses_schema_default():
    legacy_config = build_inference_config(fill_required_with_null=True).model_dump()
    legacy_config.pop("device")

    assert OpenDDEConfig.model_validate(legacy_config).device == "auto"


def test_build_inference_config_keeps_cli_overrides_highest_priority():
    cfg = build_inference_config(
        arg_str=(
            "--model_name opendde_v1 "
            "--model.N_cycle 3 "
            "--sample_diffusion.N_step 7 "
            "--triangle_attention torch"
        ),
        fill_required_with_null=True,
    )

    assert cfg.model.N_cycle == 3
    assert cfg.sample_diffusion.N_step == 7
    assert cfg.triangle_attention == "torch"
    assert cfg.c_z == 384


def test_build_inference_config_rejects_unknown_model_with_available_names():
    with pytest.raises(ValueError, match="Unsupported model_name.*opendde_v1"):
        build_inference_config(model_name="missing_model")


def test_build_inference_config_does_not_mutate_base_defaults():
    build_inference_config(fill_required_with_null=True)

    assert configs_base["c_z"] == 384
    assert configs_base["model"]["N_cycle"] == 10
    assert configs_base["model"]["msa_module"]["c_m"] == 128
    assert configs_base["model"]["template_embedder"]["n_blocks"] == 2
    assert configs_base["confidence"]["distogram"]["min_bin"] == 2.25
    assert configs_base["confidence"]["distogram"]["max_bin"] == 25.75
    assert configs_base["confidence"]["distogram"]["no_bins"] == 96


def test_predict_config_build_does_not_mutate_base_defaults():
    from runner import batch_inference

    cfg = batch_inference.build_predict_config(
        seeds="101",
        cycle=2,
        step=3,
        sample=1,
        use_msa=False,
        trimul_kernel="torch",
        triatt_kernel="torch",
        enable_cache=False,
        enable_fusion=False,
    )

    assert cfg.seeds == [101]
    assert cfg.c_z == 512
    assert cfg.model.N_cycle == 2
    assert cfg.sample_diffusion.N_step == 3
    assert cfg.need_atom_confidence is True
    assert configs_base["model"]["N_cycle"] == 10
    assert configs_base["confidence"]["distogram"]["no_bins"] == 96


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"use_msa": False, "use_rna_msa": True}, "requires --use_msa true"),
        ({"dtype": "fp16"}, "dtype"),
        ({"device": "tpu"}, "device"),
        ({"cycle": 0}, "N_cycle must be at least 1"),
        ({"step": -1}, "N_step must be at least 1"),
        ({"sample": 0}, "N_sample must be at least 1"),
    ],
)
def test_predict_config_rejects_invalid_options(kwargs, message):
    from runner import batch_inference

    with pytest.raises(ValueError, match=message):
        batch_inference.build_predict_config(**kwargs)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("N_cycle", 0),
        ("N_step", -1),
        ("N_sample", 0),
    ],
)
def test_raw_inference_config_rejects_nonpositive_schedule(path, value):
    cfg = build_inference_config()
    if path == "N_cycle":
        setattr(cfg.model, path, value)
    else:
        setattr(cfg.sample_diffusion, path, value)

    with pytest.raises(ValueError, match=rf"{path} must be at least 1"):
        validate_inference_schedule(cfg)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("chunk_size", 0),
        ("sample_diffusion_chunk_size", -1),
    ],
)
def test_raw_inference_config_rejects_nonpositive_chunk_sizes(path, value):
    cfg = build_inference_config()
    setattr(cfg.infer_setting, path, value)

    with pytest.raises(ValueError, match=rf"{path} must be at least 1 or null"):
        validate_inference_schedule(cfg)


@pytest.mark.parametrize(
    ("thresholds", "message"),
    [
        ({"invalid": 32}, "keys must be positive integers"),
        ({"0": 32}, "keys must be positive integers"),
        ({"1024": 0}, "values must be -1 or at least 1"),
        ({"1024": 32, "01024": 16}, "duplicate numeric threshold 1024"),
    ],
)
def test_raw_inference_config_rejects_invalid_chunk_thresholds(thresholds, message):
    cfg = build_inference_config()
    cfg.infer_setting.chunk_size_thresholds = thresholds

    with pytest.raises(ValueError, match=message):
        validate_inference_schedule(cfg)


def test_runner_run_config_build_does_not_mutate_base_defaults(monkeypatch):
    from runner import inference

    captured_configs = []
    monkeypatch.setattr(inference, "parse_sys_args", lambda: "")
    monkeypatch.setattr(inference, "main", lambda cfg: captured_configs.append(cfg))

    inference.run()

    assert captured_configs[0].c_z == 512
    assert configs_base["model"]["N_cycle"] == 10
    assert configs_base["model"]["msa_module"]["c_m"] == 128


def test_validate_triangle_kernels_rejects_unknown_values():
    validate_triangle_kernels("auto", "cuequivariance")
    validate_triangle_kernels("torch", "cuequivariance")
    with pytest.raises(ValueError):
        validate_triangle_kernels("unsupported", "torch")
    with pytest.raises(ValueError):
        validate_triangle_kernels("torch", "unsupported")


def test_apply_runtime_compatibility_consumes_resolved_device(monkeypatch):
    import opendde.config.inference as inference_config

    cfg = build_inference_config(
        arg_str="--triangle_attention auto --triangle_multiplicative auto",
        fill_required_with_null=True,
    )
    device = torch.device("cpu")
    seen_devices = []

    def inspect_runtime(resolved_device, *, probe_packages):
        seen_devices.append((resolved_device, probe_packages))
        return _runtime_status()

    monkeypatch.setattr(
        inference_config,
        "get_cuequivariance_runtime_status",
        inspect_runtime,
    )

    result = apply_runtime_compatibility(cfg, device)

    assert seen_devices == [(device, True)]
    assert result.triangle_attention == "torch"
    assert result.triangle_multiplicative == "torch"


def test_explicit_torch_kernels_skip_optional_package_probe(monkeypatch):
    import opendde.config.inference as inference_config

    cfg = build_inference_config(
        arg_str="--triangle_attention torch --triangle_multiplicative torch",
        fill_required_with_null=True,
    )
    probe_values = []

    def inspect_runtime(device, *, probe_packages):
        probe_values.append(probe_packages)
        return _runtime_status()

    monkeypatch.setattr(
        inference_config,
        "get_cuequivariance_runtime_status",
        inspect_runtime,
    )

    apply_runtime_compatibility(cfg, torch.device("cpu"))

    assert probe_values == [False]


def test_cc7_runtime_enforces_fp32_and_torch_kernels(monkeypatch):
    import opendde.config.inference as inference_config

    cfg = build_inference_config(
        arg_str=(
            "--dtype bf16 --triangle_attention cuequivariance "
            "--triangle_multiplicative cuequivariance"
        ),
        fill_required_with_null=True,
    )
    monkeypatch.setattr(
        inference_config,
        "get_cuequivariance_runtime_status",
        lambda device, **kwargs: _runtime_status(requires_cc7_fallback=True),
    )

    result = apply_runtime_compatibility(cfg, torch.device("cuda:0"))

    assert result.dtype == "fp32"
    assert result.triangle_attention == "torch"
    assert result.triangle_multiplicative == "torch"


def test_explicit_cuequivariance_reports_runtime_reason():
    cfg = build_inference_config(
        arg_str=(
            "--triangle_attention cuequivariance "
            "--triangle_multiplicative cuequivariance"
        ),
        fill_required_with_null=True,
    )
    status = _runtime_status("supported only on Linux x86_64")

    with pytest.raises(RuntimeError, match="supported only on Linux x86_64"):
        validate_triangle_kernel_runtime(cfg, status)


def test_predict_config_uses_shared_kalign_resolver(monkeypatch):
    from runner import batch_inference

    calls = []
    monkeypatch.setattr(
        batch_inference.kalign,
        "resolve_kalign_binary",
        lambda binary_path: calls.append(binary_path) or "/tools/kalign",
    )

    cfg = batch_inference.build_predict_config(
        use_template=True,
        kalign_binary_path="custom-kalign",
    )

    assert calls == ["custom-kalign"]
    assert cfg.data.template.kalign_binary_path == "/tools/kalign"


def test_job_seeds_prefer_command_line_then_json_then_random(monkeypatch):
    from runner import inference

    job = {"name": "job", "modelSeeds": [3, 3, 4]}
    monkeypatch.setattr(inference.random, "randint", lambda low, high: 7)

    assert inference.job_seeds(job, [1, 2]) == [1, 2]
    assert inference.job_seeds(job, None) == [3, 4]
    assert inference.job_seeds({"name": "job"}, None) == [7]
    with pytest.raises(ValueError, match="not a boolean"):
        inference.job_seeds({"name": "job", "modelSeeds": [True]}, None)


def _job_runner(tmp_path, monkeypatch, predict_job):
    from runner import inference

    runner = object.__new__(inference.InferenceRunner)
    runner.device = torch.device("cpu")
    runner.configs = SimpleNamespace(
        seeds=None, deterministic=False, dump_dir=str(tmp_path)
    )
    runner.error_dir = str(tmp_path / "ERR")
    runner.predict_job = predict_job
    monkeypatch.setattr(inference, "seed_everything", lambda **_kwargs: None)
    return runner


def test_run_jobs_reports_failures_and_finishes_the_other_jobs(tmp_path, monkeypatch):
    done = []

    def predict_job(job, seed):
        if job["name"] == "bad":
            raise OSError("disk full")
        done.append((job["name"], seed))

    runner = _job_runner(tmp_path, monkeypatch, predict_job)
    jobs = [
        {"name": "bad", "modelSeeds": [1, 2]},
        {"name": "good", "modelSeeds": [5]},
    ]

    with pytest.raises(RuntimeError, match=r"(?s)2 inference sample.*disk full"):
        runner.run_jobs(jobs)

    assert done == [("good", 5)]
    report = (tmp_path / "ERR" / "bad.txt").read_text()
    assert "bad [seed:1] failed: disk full" in report
    assert "bad [seed:2] failed: disk full" in report
    assert not (tmp_path / "ERR" / "good.txt").exists()


def test_run_jobs_removes_the_stale_report_of_a_job_that_now_succeeds(
    tmp_path, monkeypatch
):
    error_dir = tmp_path / "ERR"
    error_dir.mkdir()
    (error_dir / "job.txt").write_text("previous run failed")
    (error_dir / "other.txt").write_text("not run now")
    runner = _job_runner(tmp_path, monkeypatch, lambda job, seed: None)

    runner.run_jobs([{"name": "job", "modelSeeds": [1]}])

    assert sorted(path.name for path in error_dir.iterdir()) == ["other.txt"]


def test_main_runs_the_jobs_of_this_rank(tmp_path, monkeypatch):
    from runner import inference

    input_path = tmp_path / "input.json"
    input_path.write_text(
        '[{"name": "a", "sequences": []}, {"name": "b", "sequences": []}, '
        '{"name": "c", "sequences": []}]'
    )
    ran = []

    class Runner:
        def __init__(self, configs):
            pass

        def run_jobs(self, jobs):
            ran.extend(job["name"] for job in jobs)

    monkeypatch.setattr(inference, "InferenceRunner", Runner)
    monkeypatch.setattr(inference.DIST_WRAPPER, "rank", 1)
    monkeypatch.setattr(inference.DIST_WRAPPER, "world_size", 2)

    inference.main(SimpleNamespace(input_json_path=str(input_path)))

    assert ran == ["b"]
