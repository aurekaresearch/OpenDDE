# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
"""Minimal structure-based finetuning entry point for OpenDDE."""

from __future__ import annotations

import random
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import click
import numpy as np
import torch
import torch.nn.functional as F
from biotite.structure import AtomArray, get_chain_starts, get_residue_starts

from opendde.config.inference import (
    apply_runtime_compatibility,
    build_inference_config,
)
from opendde.config.model_registry import DEFAULT_MODEL_NAME, model_configs
from opendde.config.schema import (
    INFERENCE_DEVICE_CHOICES,
    INFERENCE_DTYPE_CHOICES,
)
from opendde.data.constants import (
    DNA_STD_RESIDUES,
    PRO_STD_RESIDUES,
    RNA_STD_RESIDUES,
)
from opendde.data.core import ccd
from opendde.data.core.featurizer import Featurizer
from opendde.data.core.filter import Filter
from opendde.data.core.parser import AddAtomArrayAnnot, MMCIFParser
from opendde.data.inference.json_parser import add_reference_features
from opendde.data.tokenizer import AtomArrayTokenizer
from opendde.data.utils import (
    data_type_transform,
    make_dummy_feature,
    pdb_to_cif,
)
from opendde.metrics.rmsd import weighted_rigid_align
from opendde.model.generator import (
    TrainingNoiseSampler,
    sample_diffusion_training,
)
from opendde.model.opendde import OpenDDE, update_input_feature_dict
from opendde.model.triangular.layers import skip_weight_init
from opendde.model.utils import distogram_breaks
from opendde.utils.checkpoint import load_checkpoint_file
from opendde.utils.download import (
    download_inference_cache,
    resolve_checkpoint_path,
)
from opendde.utils.environment import select_torch_device
from opendde.utils.logger import get_logger
from opendde.utils.logging_config import init_logging
from opendde.utils.seed import seed_everything
from opendde.utils.torch_utils import (
    cdist,
    disable_cudnn_benchmark,
    to_device,
)
from runner.cli import CONTEXT_SETTINGS
from runner.inference import inference_model_state

logger = get_logger(__name__)
SUPPORTED_MODELS = tuple(model_configs.keys())
TRAINABLE_MODES = ("diffusion", "all")
_STRUCTURE_SUFFIXES = (".cif", ".cif.gz", ".pdb")
_POLYMER_STD_RESIDUES = tuple(
    sorted(
        (set(PRO_STD_RESIDUES) | set(DNA_STD_RESIDUES) | set(RNA_STD_RESIDUES))
        - {"UNK", "N", "DN"}
    )
)


def _is_structure_file(path: Path) -> bool:
    name = path.name.lower()
    return any(name.endswith(suffix) for suffix in _STRUCTURE_SUFFIXES)


def _sample_name(path: Path) -> str:
    name = path.name
    if name.lower().endswith(".cif.gz"):
        return name[:-7]
    return path.stem


def discover_structures(input_path: str | Path) -> list[Path]:
    """Return sorted `.cif`, `.cif.gz`, or `.pdb` files from a file or directory."""
    root = Path(input_path)
    if not root.exists():
        raise FileNotFoundError(f"Finetuning input does not exist: {input_path}")
    if root.is_file():
        if not _is_structure_file(root):
            raise ValueError(
                f"Finetuning input must be a .cif, .cif.gz, or .pdb file: {input_path}"
            )
        return [root]
    if not root.is_dir():
        raise ValueError(f"Unsupported finetuning input path: {input_path}")

    paths = sorted(
        path for path in root.rglob("*") if path.is_file() and _is_structure_file(path)
    )
    if not paths:
        raise ValueError(
            f"No .cif, .cif.gz, or .pdb files found under directory: {input_path}"
        )
    return paths


def _validate_cif_polymer_metadata(
    atom_array: AtomArray,
    entity_poly_type: dict[str, str],
    poly_res_names: dict[str, Any],
    cif_path: str,
) -> None:
    """Fail fast when polymer chains lack _entity_poly or _entity_poly_seq rows."""
    undeclared: set[str] = set()
    chain_starts = get_chain_starts(atom_array, add_exclusive_stop=True)
    for c_start, c_stop in zip(chain_starts[:-1], chain_starts[1:]):
        eid = str(atom_array.label_entity_id[c_start])
        if eid in entity_poly_type:
            continue
        chain = atom_array[c_start:c_stop]
        res_starts = get_residue_starts(chain, add_exclusive_stop=False)
        n_std_poly = int(
            np.isin(chain.res_name[res_starts], _POLYMER_STD_RESIDUES).sum()
        )
        if n_std_poly >= 2:
            undeclared.add(eid)
    if undeclared:
        raise ValueError(
            f"CIF {cif_path} contains undeclared polymer entity(s) "
            f"{sorted(undeclared)} missing from _entity_poly; "
            "provide a standard mmCIF or .pdb file."
        )

    missing_poly_seq = [
        eid for eid in entity_poly_type if len(poly_res_names.get(eid, ())) == 0
    ]
    if missing_poly_seq:
        raise ValueError(
            f"CIF {cif_path} is missing non-empty _entity_poly_seq entries for "
            f"entity(s) {missing_poly_seq}; provide a standard mmCIF or .pdb file."
        )


def _parse_cif_to_sample(
    cif_path: str,
    sample_name: str,
    *,
    assembly_id: str | None = None,
) -> dict[str, Any]:
    parser = MMCIFParser(cif_path)
    atom_array = parser.get_structure(
        altloc="local_largest", model=1, bond_lenth_threshold=2.4
    )
    if atom_array is None or len(atom_array) == 0:
        raise ValueError(f"Structure is empty or exceeds size limit: {cif_path}")

    atom_array = Filter.remove_water(atom_array)
    atom_array = Filter.remove_hydrogens(atom_array)
    atom_array = parser.mse_to_met(atom_array)
    atom_array = Filter.remove_element_X(atom_array)
    if any("DIFFRACTION" in method for method in parser.methods):
        atom_array = Filter.remove_crystallization_aids(
            atom_array, parser.entity_poly_type
        )
    if len(atom_array) == 0:
        raise ValueError(f"No valid heavy atoms remain after filtering: {cif_path}")

    atom_array = parser.fix_arginine(atom_array)
    if assembly_id is not None:
        atom_array = parser.expand_assembly(atom_array, assembly_id)

    entity_poly_type = parser.entity_poly_type
    poly_res_names = parser.get_poly_res_names(atom_array) if entity_poly_type else {}
    _validate_cif_polymer_metadata(
        atom_array, entity_poly_type, poly_res_names, cif_path
    )

    atom_array = parser.add_missing_atoms_and_residues(atom_array)
    atom_array = AddAtomArrayAnnot.add_token_mol_type(atom_array, entity_poly_type)
    atom_array = AddAtomArrayAnnot.add_centre_atom_mask(atom_array)
    atom_array = AddAtomArrayAnnot.add_atom_mol_type_mask(atom_array)
    atom_array = AddAtomArrayAnnot.add_distogram_rep_atom_mask(atom_array)
    atom_array = AddAtomArrayAnnot.add_plddt_m_rep_atom_mask(atom_array)
    atom_array = AddAtomArrayAnnot.add_cano_seq_resname(atom_array)
    atom_array = AddAtomArrayAnnot.add_tokatom_idx(atom_array)
    atom_array = AddAtomArrayAnnot.add_modified_res_mask(atom_array)
    atom_array = AddAtomArrayAnnot.unique_chain_and_add_ids(atom_array)
    atom_array = AddAtomArrayAnnot.find_equiv_mol_and_assign_ids(
        atom_array, entity_poly_type=entity_poly_type
    )
    atom_array = AddAtomArrayAnnot.add_ref_space_uid(atom_array)
    atom_array = add_reference_features(atom_array)

    token_array = AtomArrayTokenizer(atom_array).get_token_array()
    featurizer = Featurizer(
        token_array,
        atom_array,
        ref_pos_augment=True,
        include_discont_poly_poly_bonds=True,
    )
    features = featurizer.get_all_input_features()
    features = make_dummy_feature(features, dummy_feats=("msa", "template"))
    features = data_type_transform(features)
    labels = featurizer.get_labels()

    finite = torch.isfinite(labels["coordinate"]).all(dim=-1)
    labels["coordinate_mask"] = labels["coordinate_mask"] * finite.long()
    labels["coordinate"] = torch.where(
        finite[:, None],
        labels["coordinate"],
        torch.zeros_like(labels["coordinate"]),
    )
    if int(labels["coordinate_mask"].sum().item()) == 0:
        raise ValueError(f"Structure has no resolved coordinates: {cif_path}")

    return {
        "name": sample_name,
        "input_feature_dict": features,
        "label_dict": labels,
        "N_token": int(features["token_index"].shape[0]),
        "N_atom": int(features["atom_to_token_idx"].shape[0]),
    }


def load_structure_sample(
    path: str | Path,
    *,
    assembly_id: str | None = None,
    max_tokens: int = 0,
) -> dict[str, Any]:
    """Parse one `.cif`, `.cif.gz`, or `.pdb` structure into features and labels."""
    structure_path = Path(path)
    name = _sample_name(structure_path)
    if structure_path.name.lower().endswith(".pdb"):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_cif = str(Path(tmp_dir) / f"{name}.cif")
            pdb_to_cif(str(structure_path), tmp_cif, entry_id=name)
            sample = _parse_cif_to_sample(tmp_cif, name, assembly_id=assembly_id)
    else:
        sample = _parse_cif_to_sample(
            str(structure_path), name, assembly_id=assembly_id
        )
    if max_tokens > 0 and sample["N_token"] > max_tokens:
        raise ValueError(
            f"Structure {name!r} has {sample['N_token']} tokens, exceeding "
            f"--max_tokens={max_tokens}."
        )
    return sample


def _sample_structure(
    active_paths: list[Path],
    rng: random.Random,
    *,
    assembly_id: str | None = None,
    max_tokens: int = 0,
) -> dict[str, Any]:
    """Draw and load one valid structure, dropping oversized or invalid entries."""
    while active_paths:
        idx = rng.randrange(len(active_paths))
        path = active_paths[idx]
        try:
            return load_structure_sample(
                path, assembly_id=assembly_id, max_tokens=max_tokens
            )
        except Exception as exc:
            logger.warning(f"Skipping structure {path}: {exc}")
            active_paths.pop(idx)
    raise RuntimeError(
        "No valid structures remain after filtering/parsing the input directory."
    )


def diffusion_mse_loss(
    x_pred: torch.Tensor,
    x_gt: torch.Tensor,
    coord_mask: torch.Tensor,
    sigma: torch.Tensor,
    sigma_data: float = 16.0,
) -> torch.Tensor:
    """EDM-weighted rigid-aligned coordinate MSE matching pretraining."""
    x_pred_f = x_pred.float()
    x_gt_f = x_gt.float()
    if x_gt_f.ndim == x_pred_f.ndim - 1:
        x_gt_f = x_gt_f.unsqueeze(-3).expand_as(x_pred_f)
    mask = coord_mask.to(device=x_pred.device, dtype=torch.float32)
    if mask.ndim == x_pred_f.ndim - 2:
        mask = mask.unsqueeze(-2).expand(x_pred_f.shape[:-1])

    x_gt_aligned = weighted_rigid_align(
        x=x_gt_f,
        x_target=x_pred_f,
        atom_weight=mask,
        stop_gradient=True,
    )
    sq_err = ((x_pred_f - x_gt_aligned) ** 2).sum(dim=-1) / 3.0
    per_sample_mse = (sq_err * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1.0)
    sigma_f = sigma.to(device=x_pred.device, dtype=torch.float32).clamp(min=1e-4)
    weight = (sigma_f**2 + sigma_data**2) / (sigma_f * sigma_data) ** 2
    return (weight * per_sample_mse).mean()


def distogram_loss(
    logits: torch.Tensor,
    x_gt: torch.Tensor,
    coord_mask: torch.Tensor,
    rep_atom_mask: torch.Tensor,
    *,
    min_bin: float,
    max_bin: float,
    no_bins: int,
) -> torch.Tensor:
    """Pairwise distance cross-entropy over resolved representative atoms."""
    rep_idx = rep_atom_mask.bool()
    rep_coords = x_gt[rep_idx].float()
    rep_mask = coord_mask[rep_idx].bool()
    pair_mask = (rep_mask[:, None] & rep_mask[None, :]).float()

    dists = cdist(rep_coords)
    breaks = distogram_breaks(
        min_bin=min_bin,
        max_bin=max_bin,
        no_bins=no_bins,
        device=logits.device,
        dtype=dists.dtype,
    )
    targets = torch.bucketize(dists, breaks, right=False)
    ce = F.cross_entropy(
        logits.float().reshape(-1, no_bins),
        targets.reshape(-1),
        reduction="none",
    ).reshape_as(dists)
    return (ce * pair_mask).sum() / pair_mask.sum().clamp(min=1.0)


def configure_trainable_parameters(
    model: torch.nn.Module, trainable: str
) -> list[torch.nn.Parameter]:
    """Freeze modules outside the selected scope while keeping fixed buffers frozen."""
    if trainable not in TRAINABLE_MODES:
        raise ValueError(
            f"trainable must be one of {TRAINABLE_MODES}; got {trainable!r}"
        )

    if trainable == "diffusion":
        for name, param in model.named_parameters():
            if not name.startswith("diffusion_module."):
                param.requires_grad_(False)
        model.eval()
        model.diffusion_module.train()
    else:
        frozen_prefixes = ("confidence_head.", "constraint_embedder.")
        for name, param in model.named_parameters():
            if name.startswith(frozen_prefixes):
                param.requires_grad_(False)
        model.train()
        if hasattr(model, "confidence_head"):
            model.confidence_head.eval()
        if hasattr(model, "constraint_embedder"):
            model.constraint_embedder.eval()

    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise RuntimeError(f"No trainable parameters selected for mode {trainable!r}")
    return params


def save_checkpoint(model: torch.nn.Module, path: str | Path) -> Path:
    """Save weights in the standard inference-compatible checkpoint format."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save({"model": state}, target)
    return target


def finetune_step(
    model: OpenDDE,
    sample: dict[str, Any],
    *,
    device: torch.device,
    autocast: Any,
    noise_sampler: TrainingNoiseSampler,
    trainable: str,
    n_cycle: int,
    diffusion_samples: int,
    distogram_weight: float = 0.03,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run one forward pass and compute the finetuning loss."""
    feat = to_device(dict(sample["input_feature_dict"]), device)
    labels = to_device(dict(sample["label_dict"]), device)
    feat = update_input_feature_dict(
        model.relative_position_encoding.generate_relp(feat)
    )
    train_trunk = trainable == "all"
    n_token = int(feat["residue_index"].shape[-1])
    trunk_chunk_size = None if train_trunk else model._get_dynamic_chunk_size(n_token)
    struct_chunk_size = (
        None
        if train_trunk or not model.enable_structural_token_expansion
        else model._get_dynamic_chunk_size(int(feat["parent_residue_idx"].shape[-1]))
    )

    with autocast:
        trunk_grad = nullcontext() if train_trunk else torch.no_grad()
        with trunk_grad:
            s_inputs, s, z = model.get_pairformer_output(
                input_feature_dict=feat,
                N_cycle=n_cycle,
                chunk_size=trunk_chunk_size,
                enable_grad_last_cycle=train_trunk,
            )
            residue_feat = feat
            residue_s_inputs, residue_s, residue_z = s_inputs, s, z
            feat, s_inputs, s, z = model.expand_to_structural_tokens(
                input_feature_dict=feat,
                s_inputs=s_inputs,
                s=s,
                z=z,
                chunk_size=struct_chunk_size,
            )
            pair_feat, _, _, pair_z = model.select_pair_output_branch(
                residue_feature_dict=residue_feat,
                residue_s_inputs=residue_s_inputs,
                residue_s=residue_s,
                residue_z=residue_z,
                structural_feature_dict=feat,
                structural_s_inputs=s_inputs,
                structural_s=s,
                structural_z=z,
            )

    x_gt_aug, x_denoised, sigma = sample_diffusion_training(
        noise_sampler=noise_sampler,
        denoise_net=model.diffusion_module,
        label_dict=labels,
        input_feature_dict=feat,
        s_inputs=s_inputs.float(),
        s_trunk=s.float(),
        z_trunk=z.float(),
        pair_z=None,
        p_lm=None,
        c_l=None,
        N_sample=diffusion_samples,
        attn_chunk_size=None,
        enable_efficient_fusion=False,
    )

    diff_loss = diffusion_mse_loss(
        x_pred=x_denoised,
        x_gt=x_gt_aug,
        coord_mask=labels["coordinate_mask"],
        sigma=sigma,
        sigma_data=model.configs.sigma_data,
    )
    total_loss = diff_loss
    metrics = {"diffusion_loss": float(diff_loss.detach().item())}

    if train_trunk and distogram_weight > 0.0:
        disto_logits = model.distogram_head(pair_z.float())
        rep_mask = (
            pair_feat["structural_distogram_rep_atom_mask"]
            if model.enable_structural_token_expansion
            and model.pair_output_space == "structural"
            else pair_feat["distogram_rep_atom_mask"]
        )
        disto_cfg = model.configs.confidence.distogram
        disto_loss = distogram_loss(
            logits=disto_logits,
            x_gt=labels["coordinate"],
            coord_mask=labels["coordinate_mask"],
            rep_atom_mask=rep_mask,
            min_bin=disto_cfg.min_bin,
            max_bin=disto_cfg.max_bin,
            no_bins=disto_cfg.no_bins,
        )
        total_loss = total_loss + distogram_weight * disto_loss
        metrics["distogram_loss"] = float(disto_loss.detach().item())

    metrics["loss"] = float(total_loss.detach().item())
    return total_loss, metrics


def finetune(
    *,
    input_path: str,
    out_dir: str = "./finetune_output",
    model_name: str = DEFAULT_MODEL_NAME,
    load_checkpoint_path: str = "",
    trainable: str = "diffusion",
    steps: int = 100,
    lr: float = 1e-5,
    weight_decay: float = 0.0,
    grad_accum: int = 1,
    grad_clip: float = 1.0,
    diffusion_samples: int = 4,
    cycle: int = 4,
    dtype: str = "bf16",
    device: str = "auto",
    trimul_kernel: str = "auto",
    triatt_kernel: str = "auto",
    save_every: int = 0,
    seed: int = 42,
    assembly_id: str | None = None,
    max_tokens: int = 0,
) -> Path:
    """Run minimal single-device finetuning and return the final checkpoint path."""
    if steps < 1:
        raise ValueError(f"--steps must be at least 1, got {steps}")
    if grad_accum < 1:
        raise ValueError(f"--grad_accum must be at least 1, got {grad_accum}")
    if diffusion_samples < 1:
        raise ValueError(
            f"--diffusion_samples must be at least 1, got {diffusion_samples}"
        )
    if cycle < 1:
        raise ValueError(f"--cycle must be at least 1, got {cycle}")
    if max_tokens < 0:
        raise ValueError(f"--max_tokens must be >= 0, got {max_tokens}")

    structure_paths = discover_structures(input_path)
    seed_everything(seed=seed, deterministic=False)

    configs = build_inference_config(
        model_name=model_name, fill_required_with_null=True
    )
    configs.load_checkpoint_path = load_checkpoint_path
    configs.model.N_cycle = cycle
    configs.dtype = dtype
    configs.device = device
    configs.triangle_multiplicative = trimul_kernel
    configs.triangle_attention = triatt_kernel
    configs.use_msa = False
    configs.data.msa.msa_depth = 1
    configs.use_template = False
    configs.use_rna_msa = False
    configs.enable_diffusion_shared_vars_cache = False
    configs.enable_efficient_fusion = False

    selected_device = select_torch_device(configs.device)
    if selected_device.type == "cuda":
        torch.cuda.set_device(selected_device)
    configs = apply_runtime_compatibility(configs, selected_device)

    download_inference_cache(configs)
    ccd.set_ccd_cache_paths(
        components_file=configs.data.ccd_components_file,
        rdkit_mol_pkl=configs.data.ccd_components_rdkit_mol_file,
    )

    cached_sample = (
        load_structure_sample(
            structure_paths[0],
            assembly_id=assembly_id,
            max_tokens=max_tokens,
        )
        if len(structure_paths) == 1
        else None
    )
    logger.info(
        f"Prepared {len(structure_paths)} structure(s) for finetuning "
        f"(model={configs.model_name}, trainable={trainable}, "
        f"device={selected_device}, dtype={configs.dtype})"
    )

    checkpoint_path = resolve_checkpoint_path(configs)
    with skip_weight_init():
        model = OpenDDE(configs).to(selected_device)
    built = [name for name in OpenDDE.TRAINING_ONLY_MODULES if hasattr(model, name)]
    model.load_state_dict(
        inference_model_state(load_checkpoint_file(checkpoint_path), keep=built),
        strict=True,
    )

    trainable_params = configure_trainable_parameters(model, trainable)
    n_trainable = sum(param.numel() for param in trainable_params)
    n_total = sum(param.numel() for param in model.parameters())
    logger.info(
        f"Loaded {checkpoint_path}; trainable parameters: "
        f"{n_trainable / 1e6:.2f}M / {n_total / 1e6:.2f}M"
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
    noise_sampler = TrainingNoiseSampler(sigma_data=configs.sigma_data)
    autocast = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if selected_device.type == "cuda" and configs.dtype == "bf16"
        else nullcontext()
    )

    rng = random.Random(seed)
    active_paths = list(structure_paths)
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    with disable_cudnn_benchmark(selected_device):
        for step in range(1, steps + 1):
            step_start = time.time()
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            accum_diff = 0.0
            accum_disto = 0.0

            skip_step = False
            for _ in range(grad_accum):
                sample = (
                    cached_sample
                    if cached_sample is not None
                    else _sample_structure(
                        active_paths,
                        rng,
                        assembly_id=assembly_id,
                        max_tokens=max_tokens,
                    )
                )
                loss, metrics = finetune_step(
                    model,
                    sample,
                    device=selected_device,
                    autocast=autocast,
                    noise_sampler=noise_sampler,
                    trainable=trainable,
                    n_cycle=cycle,
                    diffusion_samples=diffusion_samples,
                )
                if not torch.isfinite(loss):
                    logger.warning(
                        f"step {step}/{steps}: non-finite loss on {sample['name']}; "
                        "skipping optimizer update"
                    )
                    skip_step = True
                    break
                (loss / grad_accum).backward()
                accum_loss += metrics["loss"] / grad_accum
                accum_diff += metrics["diffusion_loss"] / grad_accum
                accum_disto += metrics.get("distogram_loss", 0.0) / grad_accum

            if skip_step:
                optimizer.zero_grad(set_to_none=True)
                continue

            if grad_clip > 0.0:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
                grads_finite = bool(torch.isfinite(grad_norm).item())
            else:
                grads_finite = all(
                    bool(torch.isfinite(param.grad).all().item())
                    for param in trainable_params
                    if param.grad is not None
                )
            if not grads_finite:
                logger.warning(
                    f"step {step}/{steps}: non-finite gradients; "
                    "skipping optimizer update"
                )
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()

            elapsed = time.time() - step_start
            msg = f"step {step}/{steps}: loss={accum_loss:.4f} diff={accum_diff:.4f}"
            if trainable == "all":
                msg += f" disto={accum_disto:.4f}"
            msg += f" ({elapsed:.2f}s)"
            logger.info(msg)

            if save_every > 0 and step % save_every == 0 and step < steps:
                ckpt_path = save_checkpoint(model, out_root / f"step_{step}.pt")
                logger.info(f"Saved checkpoint: {ckpt_path}")

    final_path = save_checkpoint(model, out_root / "finetuned.pt")
    logger.info(f"Finetuning complete; saved checkpoint to {final_path}")
    return final_path


@click.command(context_settings=CONTEXT_SETTINGS)
@click.option(
    "-i",
    "--input",
    "input_path",
    type=str,
    required=True,
    help="Input .cif/.cif.gz/.pdb structure file or directory.",
)
@click.option(
    "-o",
    "--out_dir",
    type=str,
    default="./finetune_output",
    help="Directory to write finetuned checkpoints.",
)
@click.option(
    "-n",
    "--model_name",
    type=click.Choice(SUPPORTED_MODELS),
    default=DEFAULT_MODEL_NAME,
    help="Model architecture.",
)
@click.option(
    "--load_checkpoint_path",
    type=str,
    default="",
    help="Pretrained checkpoint path. Defaults to $OPENDDE_ROOT_DIR/checkpoint/.",
)
@click.option(
    "--trainable",
    type=click.Choice(TRAINABLE_MODES, case_sensitive=False),
    default="diffusion",
    help="Parameters to finetune: 'diffusion' (default, lower VRAM) or 'all'.",
)
@click.option("--steps", type=int, default=100, help="Number of optimizer steps.")
@click.option("--lr", type=float, default=1e-5, help="AdamW learning rate.")
@click.option("--weight_decay", type=float, default=0.0, help="AdamW weight decay.")
@click.option(
    "--grad_accum",
    type=int,
    default=1,
    help="Gradient accumulation steps per optimizer update.",
)
@click.option(
    "--grad_clip",
    type=float,
    default=1.0,
    help="Maximum gradient L2 norm (<= 0 disables clipping).",
)
@click.option(
    "--diffusion_samples",
    type=int,
    default=4,
    help="Noisy diffusion samples per structure step.",
)
@click.option(
    "-c",
    "--cycle",
    type=int,
    default=4,
    help="Number of Pairformer recycling cycles.",
)
@click.option(
    "-d",
    "--dtype",
    type=click.Choice(INFERENCE_DTYPE_CHOICES, case_sensitive=False),
    default="bf16",
    help="Trunk precision on CUDA ('bf16' or 'fp32'; diffusion stays fp32).",
)
@click.option(
    "--device",
    type=click.Choice(INFERENCE_DEVICE_CHOICES, case_sensitive=False),
    default="auto",
    help="Device ('auto', 'cuda', or 'cpu').",
)
@click.option(
    "--trimul_kernel",
    type=click.Choice(("auto", "cuequivariance", "torch"), case_sensitive=False),
    default="auto",
    help="Triangle multiplicative update kernel.",
)
@click.option(
    "--triatt_kernel",
    type=click.Choice(("auto", "cuequivariance", "torch"), case_sensitive=False),
    default="auto",
    help="Triangle attention kernel.",
)
@click.option(
    "--save_every",
    type=int,
    default=0,
    help="Save intermediate checkpoints every N steps (0 saves only the final model).",
)
@click.option("--seed", type=int, default=42, help="Random seed.")
@click.option(
    "--assembly_id",
    type=str,
    default=None,
    help="Optional mmCIF bioassembly ID to expand.",
)
@click.option(
    "--max_tokens",
    type=int,
    default=0,
    help="Reject structures exceeding this token count (0 disables the limit).",
)
def main(**options: Any) -> None:
    """Minimal structure-based finetuning for OpenDDE."""
    init_logging()
    finetune(**options)


if __name__ == "__main__":
    main()
