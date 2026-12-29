# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
import json
import logging
import os
import platform
import random
import time
import traceback
from collections.abc import Collection, Mapping
from contextlib import ExitStack, contextmanager, nullcontext
from os.path import join as opjoin
from typing import Any

import torch

from opendde.config.common.parser import parse_sys_args
from opendde.config.inference import (
    apply_runtime_compatibility,
    build_inference_config,
)
from opendde.config.schema import OpenDDEConfig
from opendde.data.inference.featurizer import InferenceFeaturizer
from opendde.data.inference.input_validation import (
    validate_inference_jobs,
    validate_inference_seed,
)
from opendde.model.opendde import OpenDDE
from opendde.model.triangular.layers import skip_weight_init
from opendde.utils.checkpoint import load_checkpoint_file, select_model_state
from opendde.utils.distributed import DIST_WRAPPER
from opendde.utils.download import (
    download_inference_cache,
    resolve_checkpoint_path,
)
from opendde.utils.environment import select_torch_device
from opendde.utils.logging_config import init_logging
from opendde.utils.seed import seed_everything
from opendde.utils.torch_utils import (
    cleanup_device_memory,
    disable_cudnn_benchmark,
    to_device,
)
from runner.dumper import DataDumper

logger = logging.getLogger(__name__)


def inference_model_state(
    checkpoint: Mapping[str, Any], keep: Collection[str] = ()
) -> dict[str, torch.Tensor]:
    """The weights inference runs with.

    A training checkpoint contributes its EMA weights without the
    training-only conditioning modules, except those named in ``keep`` (the ones
    the model builds); a released checkpoint holds one weight set. DDP
    ``module.`` prefixes are removed.
    """
    state = select_model_state(checkpoint, weights="ema")
    state = {key.removeprefix("module."): value for key, value in state.items()}
    return {
        key: value
        for key, value in state.items()
        if key.split(".", 1)[0] not in OpenDDE.TRAINING_ONLY_MODULES
        or key.split(".", 1)[0] in keep
    }


def update_inference_configs(configs: OpenDDEConfig, n_token: int) -> OpenDDEConfig:
    """Run diffusion and the confidence head without autocast unless the
    sample is too large to fit in fp32."""
    if n_token > 3840:
        configs.skip_amp.confidence_head = False
        configs.skip_amp.sample_diffusion = False
    elif n_token > 2560:
        configs.skip_amp.confidence_head = False
        configs.skip_amp.sample_diffusion = True
    else:
        configs.skip_amp.confidence_head = True
        configs.skip_amp.sample_diffusion = True
    return configs


def load_inference_jobs(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        return validate_inference_jobs(json.load(handle))


def job_seeds(job: Mapping[str, Any], cli_seeds: list[int] | None) -> list[int]:
    """The command-line seeds, else the job's modelSeeds, else one random seed."""
    configured = cli_seeds or job.get("modelSeeds") or []
    seeds = [
        validate_inference_seed(seed, location=f"seed for job {job['name']!r}")
        for seed in configured
    ]
    return list(dict.fromkeys(seeds)) or [random.randint(1, 65536)]


class InferenceRunner:
    """Loads the model once and predicts inference jobs with it."""

    def __init__(self, configs: OpenDDEConfig) -> None:
        self.device = select_torch_device(
            configs.device, local_rank=DIST_WRAPPER.local_rank
        )
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        self.configs = apply_runtime_compatibility(configs, self.device)
        logger.info(
            f"Rank {DIST_WRAPPER.rank}/{DIST_WRAPPER.world_size} "
            f"inferring on {self.device}"
        )
        if self.device.type == "mps":
            logger.info(
                "Apple MPS backend selected; dtype=%s, triangle kernels: "
                "multiplicative=%s, attention=%s.",
                self.configs.dtype,
                self.configs.triangle_multiplicative,
                self.configs.triangle_attention,
            )
        download_inference_cache(self.configs)
        # A strict load overwrites every weight, so skip their random init.
        with skip_weight_init() if self.configs.load_strict else nullcontext():
            self.model = OpenDDE(self.configs).to(self.device)
        self.load_checkpoint()
        self.featurizer = InferenceFeaturizer(self.configs)
        self.dumper = DataDumper(
            base_dir=self.configs.dump_dir,
            need_atom_confidence=self.configs.need_atom_confidence,
            sorted_by_ranking_score=self.configs.sorted_by_ranking_score,
        )
        self.error_dir = opjoin(self.configs.dump_dir, "ERR")

    def load_checkpoint(self) -> None:
        checkpoint_path = resolve_checkpoint_path(self.configs)
        logger.info(f"Loading {checkpoint_path}, strict: {self.configs.load_strict}")
        built = [m for m in OpenDDE.TRAINING_ONLY_MODULES if hasattr(self.model, m)]
        self.model.load_state_dict(
            state_dict=inference_model_state(
                load_checkpoint_file(checkpoint_path), keep=built
            ),
            strict=self.configs.load_strict,
        )
        self.model.eval()
        n_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Model parameters: {n_params / 1e6:.2f}M")

    @torch.no_grad()
    def predict(self, data: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        update_inference_configs(self.configs, data["N_token"])
        autocast = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.device.type in {"cuda", "mps"} and self.configs.dtype == "bf16"
            else nullcontext()
        )
        with autocast:
            prediction, _, _ = self.model(
                input_feature_dict=to_device(data["input_feature_dict"], self.device),
                label_full_dict=None,
                label_dict=None,
                mode="inference",
            )
        return prediction

    def predict_job(self, job: Mapping[str, Any], seed: int) -> None:
        """Featurize, predict and write one job with one seed."""
        name = job["name"]
        data, atom_array = self.featurizer.featurize(job)
        data["input_feature_dict"]["inference_seed"] = torch.tensor(
            seed, dtype=torch.long
        )
        logger.info(
            f"{name} [seed:{seed}]: N_asym {data['N_asym']}, N_token "
            f"{data['N_token']}, N_atom {data['N_atom']}, N_msa {data['N_msa']}"
        )
        self.dumper.dump(
            group_name="",
            pdb_id=name,
            seed=seed,
            pred_dict=self.predict(data),
            atom_array=atom_array,
            entity_poly_type={
                k: v for k, v in data["entity_poly_type"].items() if v != "non-polymer"
            },
        )

    def run_jobs(self, jobs: list[dict[str, Any]]) -> None:
        """Predict every job with each of its seeds.

        A failure is written to ERR/<name>.txt and the remaining jobs still
        run; the call raises once all jobs are done if any failed.
        """
        cli_seeds = list(self.configs.seeds) if self.configs.seeds else None
        failures = []
        with disable_cudnn_benchmark(self.device):
            for job in jobs:
                name = job["name"]
                error_path = opjoin(self.error_dir, f"{name}.txt")
                if os.path.exists(error_path):  # from an earlier run
                    os.remove(error_path)
                for seed in job_seeds(job, cli_seeds):
                    # Seed before featurization so a result depends only on
                    # its job and seed, not on which jobs ran before it.
                    seed_everything(seed=seed, deterministic=self.configs.deterministic)
                    start = time.time()
                    try:
                        self.predict_job(job, seed)
                    except Exception as exc:
                        message = (
                            f"{name} [seed:{seed}] failed: {exc}\n"
                            f"{traceback.format_exc()}"
                        )
                        logger.error(message)
                        os.makedirs(self.error_dir, exist_ok=True)
                        with open(error_path, "a", encoding="utf-8") as handle:
                            handle.write(message)
                        failures.append(message)
                    else:
                        logger.info(
                            f"{name} [seed:{seed}] written to {self.configs.dump_dir} "
                            f"in {time.time() - start:.2f}s"
                        )
                    cleanup_device_memory(self.device)
        if failures:
            raise RuntimeError(
                f"{len(failures)} inference sample(s) failed. "
                f"First error:\n{failures[0]}"
            )


@contextmanager
def opendde_kernel_inference_context(configs: OpenDDEConfig):
    """Enter the optional ``opendde_kernel`` inference context when installed.

    Must be entered before job sharding and ``InferenceRunner`` construction so
    single-GPU and multi-GPU context-parallel (``torchrun``) hooks and
    ``DIST_WRAPPER`` coordinates are configured consistently.

    Only a missing optional ``opendde_kernel`` package is treated as a no-op
    (unless ``OPENDDE_KERNEL=1`` explicitly requires it); all runtime failures
    from an installed ``opendde_kernel`` propagate unchanged.
    """
    switch = os.environ.get("OPENDDE_KERNEL", "auto").strip().lower()
    try:
        import opendde_kernel
    except ModuleNotFoundError as exc:
        if exc.name != "opendde_kernel":
            raise
        if switch == "1":
            raise RuntimeError(
                "OPENDDE_KERNEL=1 was requested, but 'opendde-kernel' is not installed."
            ) from exc
        yield
        return

    context_factory = getattr(opendde_kernel, "opendde_inference_context", None)
    if context_factory is None:
        if switch == "1":
            raise RuntimeError(
                "OPENDDE_KERNEL=1 was requested, but the installed opendde_kernel "
                "package does not expose opendde_inference_context()."
            )
        logger.warning(
            "Installed opendde_kernel lacks opendde_inference_context(); "
            "continuing with standard OpenDDE inference."
        )
        yield
        return

    if switch != "0" and getattr(configs, "model_name", None) == "opendde_v1":
        if switch == "1":
            raise RuntimeError(
                "OPENDDE_KERNEL=1 requires an opendde_v2 model; "
                "opendde_v1 checkpoints are incompatible with OpenDDE-Kernel."
            )
        logger.debug(
            "Skipping OpenDDE-Kernel auto-activation for model_name=%r.",
            configs.model_name,
        )
        yield
        return

    with ExitStack() as stack:
        if (
            switch != "0"
            and getattr(configs, "device", None) in ("auto", "cuda")
            and platform.system() == "Linux"
            and platform.machine().lower() in ("aarch64", "arm64")
        ):
            # Kernel 1.1.1 defaults to cuEq, which is unavailable on ARM64.
            # Its portable CP profiles also require cuEq for fallback operators.
            defaults = {"LIFERNEL_FALLBACK_BACKEND": "torch"}
            if int(os.environ.get("WORLD_SIZE", "1")) > 1:
                defaults["LIFERNEL_CP_INFERENCE_PROFILE"] = "baseline"
            for key, value in defaults.items():
                if key not in os.environ:
                    os.environ[key] = value
                    stack.callback(os.environ.pop, key, None)

        stack.enter_context(context_factory(configs))
        yield


def main(configs: OpenDDEConfig) -> None:
    """Predict this rank's share of the jobs in ``configs.input_json_path``."""
    with opendde_kernel_inference_context(configs):
        jobs = load_inference_jobs(configs.input_json_path)
        InferenceRunner(configs).run_jobs(
            jobs[DIST_WRAPPER.rank :: DIST_WRAPPER.world_size]
        )


def run() -> None:
    init_logging()
    try:
        arg_str = parse_sys_args()
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from None
    configs = build_inference_config(arg_str=arg_str, fill_required_with_null=True)
    logger.info(
        f"Inference by OpenDDE: model_name: {configs.model_name}, dtype: "
        f"{configs.dtype}, cycle={configs.model.N_cycle}, "
        f"step={configs.sample_diffusion.N_step}"
    )
    main(configs)


if __name__ == "__main__":
    run()
