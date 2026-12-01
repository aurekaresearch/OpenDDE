# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
import copy
import hashlib
import json
import os
import time
from contextlib import contextmanager
from typing import Any, Optional

import torch
import torch.nn as nn

from opendde.config.schema import OpenDDEConfig
from opendde.data.tokenizer import STRUCTURAL_TOKEN_ROLES
from opendde.model import sample_confidence
from opendde.model.generator import (
    InferenceNoiseScheduler,
    sample_diffusion,
)
from opendde.model.modules.confidence import ConfidenceHead
from opendde.model.modules.diffusion import DiffusionModule
from opendde.model.modules.embedders import (
    ConstraintEmbedder,
    InputFeatureEmbedder,
    RelativePositionEncoding,
)
from opendde.model.modules.head import DistogramHead
from opendde.model.modules.pairformer import (
    MSAModule,
    PairformerStack,
    TemplateEmbedder,
)
from opendde.model.modules.primitives import LinearNoBias
from opendde.model.modules.structural_tokens import StructuralTokenExpander
from opendde.model.shape_complementarity import (
    build_shape_comp_pred_outputs,
    compute_shape_complementarity_fields,
    get_shape_comp_atom_mask,
)
from opendde.model.triangular.layers import LayerNorm
from opendde.utils.logger import get_logger
from opendde.utils.torch_utils import autocasting_disable_decorator

logger = get_logger(__name__)


@contextmanager
def _tf32_runtime_scope(enabled: bool):
    """Apply one model's TF32 policy without leaking it to the host process."""

    previous_matmul = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = bool(enabled)
    torch.backends.cudnn.allow_tf32 = bool(enabled)
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul
        torch.backends.cudnn.allow_tf32 = previous_cudnn


def update_input_feature_dict(input_feature_dict: dict[str, Any]) -> dict[str, Any]:
    """
    Lines 1-3 of Algorithm 5 compute d_lm, v_lm, and pad_info utilized in the AtomAttentionEncoder.
    Args:
            input_feature_dict (dict[str, Any]): input features
    Returns:
            input_feature_dict (dict[str, Any]): input features
    """
    from opendde.model.modules.transformer import rearrange_qk_to_dense_trunk

    with torch.no_grad():
        # Prepare tensors in dense trunks for local operations
        q_trunked_list, k_trunked_list, pad_info = rearrange_qk_to_dense_trunk(
            q=[input_feature_dict["ref_pos"], input_feature_dict["ref_space_uid"]],
            k=[input_feature_dict["ref_pos"], input_feature_dict["ref_space_uid"]],
            dim_q=[-2, -1],
            dim_k=[-2, -1],
            n_queries=32,
            n_keys=128,
            compute_mask=True,
        )
        # Compute atom pair feature
        d_lm = (
            q_trunked_list[0][..., None, :] - k_trunked_list[0][..., None, :, :]
        )  # [..., n_blocks, n_queries, n_keys, 3]
        v_lm = (
            q_trunked_list[1][..., None].int() == k_trunked_list[1][..., None, :].int()
        ).unsqueeze(dim=-1)  # [..., n_blocks, n_queries, n_keys, 1]
        input_feature_dict["d_lm"] = d_lm
        input_feature_dict["v_lm"] = v_lm
        input_feature_dict["pad_info"] = pad_info
        return input_feature_dict


_TFG_ONLY_FEATURES = frozenset(
    {
        "pairwise_distance_index",
        "pairwise_distance_is_bond",
        "pairwise_distance_is_angle",
        "pairwise_distance_upper_bound",
        "pairwise_distance_lower_bound",
        "interchain_bond_index",
        "symmetric_chain_index",
        "stereo_bond_index",
        "stereo_bond_orientation",
        "chiral_index",
        "chiral_orientation",
        "planar_improper_index",
        "planar_improper_is_carbonyl",
        "linear_triple_bond_index",
        "experimental_torsion_index",
        "experimental_torsion_force_constant",
        "experimental_torsion_sign",
    }
)  # read only by the guidance terms (checked: no use in opendde/model), so they must not make the trunk cache key differ between guided and unguided inputs


class OpenDDE(nn.Module):
    """
    Implements the OpenDDE prediction loop.
    """

    # Optional checkpoint modules skipped on load unless built by the model.
    TRAINING_ONLY_MODULES = ("constraint_embedder",)

    def __init__(self, configs: OpenDDEConfig) -> None:
        super(OpenDDE, self).__init__()
        self.configs = configs
        torch.backends.cuda.matmul.allow_tf32 = self.configs.enable_tf32
        # Some constants
        self.enable_diffusion_shared_vars_cache = (
            self.configs.enable_diffusion_shared_vars_cache
        )
        self.enable_efficient_fusion = self.configs.enable_efficient_fusion
        self.N_cycle = self.configs.model.N_cycle

        self.inference_noise_scheduler = InferenceNoiseScheduler(
            **configs.inference_noise_scheduler
        )

        # Model
        self.input_embedder = InputFeatureEmbedder(**configs.model.input_embedder)
        self.relative_position_encoding = RelativePositionEncoding(
            **configs.model.relative_position_encoding
        )
        self.template_embedder = TemplateEmbedder(**configs.model.template_embedder)
        self.msa_module = MSAModule(
            **configs.model.msa_module,
            msa_configs=configs.data["msa"],
        )
        if configs.get("constraint_embedder", False):
            self.constraint_embedder = ConstraintEmbedder(c_z=configs.c_z)
        self.pairformer_stack = PairformerStack(**configs.model.pairformer)
        diffusion_module_configs = copy.deepcopy(
            configs.model.diffusion_module.to_dict()
        )

        self.diffusion_module = DiffusionModule(**diffusion_module_configs)
        self.distogram_head = DistogramHead(**configs.model.distogram_head)
        self.confidence_head = ConfidenceHead(**configs.model.confidence_head)

        self.c_s, self.c_z, self.c_s_inputs = (
            configs.c_s,
            configs.c_z,
            configs.c_s_inputs,
        )
        self.linear_no_bias_sinit = LinearNoBias(
            in_features=self.c_s_inputs, out_features=self.c_s
        )
        self.linear_no_bias_zinit1 = LinearNoBias(
            in_features=self.c_s, out_features=self.c_z
        )
        self.linear_no_bias_zinit2 = LinearNoBias(
            in_features=self.c_s, out_features=self.c_z
        )
        self.linear_no_bias_token_bond = LinearNoBias(
            in_features=1, out_features=self.c_z
        )
        self.linear_no_bias_z_cycle = LinearNoBias(
            in_features=self.c_z, out_features=self.c_z
        )
        self.linear_no_bias_s = LinearNoBias(
            in_features=self.c_s, out_features=self.c_s
        )
        self.layernorm_z_cycle = LayerNorm(self.c_z)
        self.layernorm_s = LayerNorm(self.c_s)
        structural_token_expansion_configs = configs.model.structural_token_expansion
        self.enable_structural_token_expansion = (
            structural_token_expansion_configs.enable
        )
        self.pair_output_space = structural_token_expansion_configs.pair_output_space
        if self.pair_output_space not in {"residue", "structural"}:
            raise ValueError(
                "model.structural_token_expansion.pair_output_space must be "
                f"'residue' or 'structural'; got {self.pair_output_space!r}"
            )
        structural_refiner_configs = (
            structural_token_expansion_configs.structural_refiner
        )
        self.enable_structural_token_refiner = (
            self.enable_structural_token_expansion and structural_refiner_configs.enable
        )
        if self.enable_structural_token_expansion:
            required_n_roles = max(STRUCTURAL_TOKEN_ROLES.values()) + 1
            configured_n_roles = structural_token_expansion_configs.n_roles
            if configured_n_roles < required_n_roles:
                raise ValueError(
                    "model.structural_token_expansion.n_roles="
                    f"{configured_n_roles} is too small; need at least "
                    f"{required_n_roles} for structural token roles "
                    f"{STRUCTURAL_TOKEN_ROLES}"
                )
            self.structural_token_expander = StructuralTokenExpander(
                c_s=self.c_s,
                c_z=self.c_z,
                c_s_inputs=self.c_s_inputs,
                n_roles=configured_n_roles,
                init_mode=structural_token_expansion_configs.init_mode,
                role_init_std=structural_token_expansion_configs.role_init_std,
                pair_feature_init_std=(
                    structural_token_expansion_configs.pair_feature_init_std
                ),
                attention_bias_init=(
                    structural_token_expansion_configs.attention_bias_init
                ),
                pair_projection_mode=(
                    structural_token_expansion_configs.pair_projection_mode
                ),
                pair_chunk_size=structural_token_expansion_configs.pair_chunk_size,
            )
            if self.enable_structural_token_refiner:
                self.structural_token_refiner = PairformerStack(
                    n_blocks=structural_refiner_configs.n_blocks,
                    n_heads=structural_refiner_configs.n_heads,
                    c_z=self.c_z,
                    c_s=self.c_s,
                    num_intermediate_factor=(
                        structural_refiner_configs.num_intermediate_factor
                    ),
                    dropout=structural_refiner_configs.get("dropout", 0.0),
                    blocks_per_ckpt=structural_refiner_configs.blocks_per_ckpt,
                    hidden_scale_up=structural_refiner_configs.hidden_scale_up,
                )

        # Zero init the recycling layer
        nn.init.zeros_(self.linear_no_bias_z_cycle.weight)
        nn.init.zeros_(self.linear_no_bias_s.weight)

    def run_structural_token_refiner(
        self,
        s: torch.Tensor,
        z: torch.Tensor,
        extra_attn_bias: Optional[torch.Tensor],
        chunk_size: Optional[int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the structural-token Pairformer refiner."""
        return self.structural_token_refiner(
            s=s,
            z=z,
            pair_mask=None,
            triangle_multiplicative=self.configs.triangle_multiplicative,
            triangle_attention=self.configs.triangle_attention,
            chunk_size=chunk_size,
            extra_attn_bias=extra_attn_bias,
        )

    def expand_to_structural_tokens(
        self,
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        chunk_size: Optional[int] = None,
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
        if not self.enable_structural_token_expansion:
            return input_feature_dict, s_inputs, s, z

        required_features = [
            "parent_residue_idx",
            "subtoken_role_id",
            "structural_token_index",
            "atom_to_structural_token_idx",
            "atom_to_structural_tokatom_idx",
            "structural_distogram_rep_atom_mask",
            "structural_pae_rep_atom_mask",
            "structural_has_frame",
            "structural_frame_atom_index",
        ]
        missing_features = [
            key for key in required_features if key not in input_feature_dict
        ]
        if missing_features:
            raise KeyError(
                "Structural token expansion is enabled, but input_feature_dict is "
                "missing required structural feature(s): " + ", ".join(missing_features)
            )

        structural_feature_dict = dict(input_feature_dict)
        for residue_feature in [
            "token_index",
            "asym_id",
            "residue_index",
            "entity_id",
            "sym_id",
            "atom_to_token_idx",
            "atom_to_tokatom_idx",
            "has_frame",
            "frame_atom_index",
            "pae_rep_atom_mask",
            "distogram_rep_atom_mask",
        ]:
            structural_feature_dict[f"residue_level_{residue_feature}"] = (
                input_feature_dict[residue_feature]
            )
        parent = input_feature_dict["parent_residue_idx"].long()
        s_inputs, s, z, structural_pair_features = self.structural_token_expander(
            input_feature_dict=input_feature_dict,
            s_inputs_res=s_inputs,
            s_res=s,
            z_res=z,
        )

        structural_feature_dict["token_index"] = input_feature_dict[
            "structural_token_index"
        ].long()
        structural_feature_dict["atom_to_token_idx"] = input_feature_dict[
            "atom_to_structural_token_idx"
        ].long()
        structural_feature_dict["atom_to_tokatom_idx"] = input_feature_dict[
            "atom_to_structural_tokatom_idx"
        ].long()
        for token_feature in ["asym_id", "residue_index", "entity_id", "sym_id"]:
            structural_feature_dict[token_feature] = input_feature_dict[
                token_feature
            ].index_select(dim=-1, index=parent)

        structural_feature_dict["has_frame"] = input_feature_dict[
            "structural_has_frame"
        ]
        structural_feature_dict["frame_atom_index"] = input_feature_dict[
            "structural_frame_atom_index"
        ]
        for feature_name, feature_value in structural_pair_features.items():
            structural_feature_dict[feature_name] = feature_value
        structural_feature_dict = self.relative_position_encoding.generate_relp(
            structural_feature_dict
        )
        if self.enable_structural_token_refiner:
            s, z = self.run_structural_token_refiner(
                s=s,
                z=z,
                extra_attn_bias=structural_feature_dict.get(
                    "structural_pair_attn_bias", None
                ),
                chunk_size=chunk_size,
            )
        self.drop_residue_only_features_for_structural_branch(structural_feature_dict)
        return structural_feature_dict, s_inputs, s, z

    def select_pair_output_branch(
        self,
        residue_feature_dict: dict[str, Any],
        residue_s_inputs: torch.Tensor,
        residue_s: torch.Tensor,
        residue_z: torch.Tensor,
        structural_feature_dict: dict[str, Any],
        structural_s_inputs: torch.Tensor,
        structural_s: torch.Tensor,
        structural_z: torch.Tensor,
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
        if (
            self.enable_structural_token_expansion
            and self.pair_output_space == "residue"
        ):
            return residue_feature_dict, residue_s_inputs, residue_s, residue_z
        return structural_feature_dict, structural_s_inputs, structural_s, structural_z

    @staticmethod
    def drop_residue_only_features_for_structural_branch(
        input_feature_dict: dict[str, Any],
    ) -> None:
        """
        Keep MSA/template strictly residue-level.

        After trunk, structural-token branches consume expanded s/z plus structural
        metadata. Residue-column features are removed from this local branch dict so
        downstream code cannot accidentally treat them as structural-token features.
        """
        residue_only_keys = {
            "msa",
            "has_deletion",
            "deletion_value",
            "msa_mask",
            "profile",
            "deletion_mean",
            "token_bonds",
        }
        for key in list(input_feature_dict.keys()):
            if key in residue_only_keys or key.startswith("template_"):
                input_feature_dict.pop(key, None)

    @staticmethod
    def pool_pair_matrix_to_residue_max(
        values: torch.Tensor, parent: torch.Tensor, n_residue: int
    ) -> torch.Tensor:
        n_struct = parent.numel()
        pair_index = (
            (parent[:, None] * n_residue + parent[None, :])
            .reshape(-1)
            .to(device=values.device)
        )
        flat_values = values.reshape(*values.shape[:-2], n_struct * n_struct)
        prefix_shape = flat_values.shape[:-1]
        out = values.new_full(
            (*prefix_shape, n_residue * n_residue),
            torch.finfo(values.dtype).min,
        )
        index = pair_index.reshape((1,) * len(prefix_shape) + (-1,)).expand(
            *prefix_shape, n_struct * n_struct
        )
        out.scatter_reduce_(
            dim=-1,
            index=index,
            src=flat_values,
            reduce="amax",
            include_self=True,
        )
        return out.reshape(*prefix_shape, n_residue, n_residue)

    @staticmethod
    def get_parent_representative_token_idx(
        parent: torch.Tensor, role: torch.Tensor, n_residue: int
    ) -> torch.Tensor:
        """
        Pick the public residue representative in structural-token space.

        Polymer residues prefer their BB token so public PAE/PDE preserve
        backbone-frame residue semantics. Non-polymer/atom-token parents fall
        back to their first structural token.
        """
        backbone_roles = {
            STRUCTURAL_TOKEN_ROLES["protein_bb"],
            STRUCTURAL_TOKEN_ROLES["dna_bb"],
            STRUCTURAL_TOKEN_ROLES["rna_bb"],
        }
        parent_list = parent.detach().cpu().tolist()
        role_list = role.detach().cpu().tolist()
        representative_idx = [-1] * n_residue
        for token_idx, parent_idx in enumerate(parent_list):
            if representative_idx[parent_idx] < 0:
                representative_idx[parent_idx] = token_idx
        for token_idx, (parent_idx, role_id) in enumerate(zip(parent_list, role_list)):
            if role_id in backbone_roles:
                representative_idx[parent_idx] = token_idx
        if any(token_idx < 0 for token_idx in representative_idx):
            raise ValueError(
                "Could not find a structural representative token for every parent "
                f"residue: {representative_idx}"
            )
        return torch.tensor(representative_idx, dtype=torch.long, device=parent.device)

    def get_residue_level_confidence_inputs(
        self,
        input_feature_dict: dict[str, Any],
        pae_logits: torch.Tensor,
        pde_logits: torch.Tensor,
        contact_probs: torch.Tensor,
        target_device: Optional[torch.device] = None,
    ) -> dict[str, torch.Tensor]:
        target_device = target_device or pae_logits.device
        parent = input_feature_dict.get("parent_residue_idx", None)
        role = input_feature_dict.get("subtoken_role_id", None)
        residue_level_keys = (
            "residue_level_asym_id",
            "residue_level_has_frame",
            "residue_level_atom_to_token_idx",
        )
        has_residue_level_features = all(
            key in input_feature_dict for key in residue_level_keys
        )
        is_structural_pair_space = (
            parent is not None
            and role is not None
            and has_residue_level_features
            and pae_logits.shape[-3] == parent.numel()
            and pae_logits.shape[-2] == parent.numel()
            and pde_logits.shape[-3] == parent.numel()
            and pde_logits.shape[-2] == parent.numel()
            and contact_probs.shape[-2] == parent.numel()
            and contact_probs.shape[-1] == parent.numel()
        )
        if not is_structural_pair_space:
            return {
                "pae_logits": pae_logits.to(device=target_device),
                "pde_logits": pde_logits.to(device=target_device),
                "contact_probs": contact_probs.to(device=target_device),
                "token_asym_id": input_feature_dict["asym_id"].to(device=target_device),
                "token_has_frame": input_feature_dict["has_frame"].to(
                    device=target_device
                ),
                "atom_to_token_idx": input_feature_dict["atom_to_token_idx"].to(
                    device=target_device
                ),
            }

        parent = parent.long().to(device=pae_logits.device)
        n_residue = int(parent.max().item()) + 1
        representative_idx = self.get_parent_representative_token_idx(
            parent=parent,
            role=role.long().to(device=pae_logits.device),
            n_residue=n_residue,
        )
        residue_pae_logits = pae_logits.index_select(
            dim=-3, index=representative_idx
        ).index_select(dim=-2, index=representative_idx)
        residue_pde_logits = pde_logits.index_select(
            dim=-3, index=representative_idx
        ).index_select(dim=-2, index=representative_idx)
        pooled_contact_probs = self.pool_pair_matrix_to_residue_max(
            values=contact_probs.to(device=pae_logits.device, dtype=torch.float32),
            parent=parent,
            n_residue=n_residue,
        )
        return {
            "pae_logits": residue_pae_logits.to(
                device=target_device, dtype=pae_logits.dtype
            ),
            "pde_logits": residue_pde_logits.to(
                device=target_device, dtype=pde_logits.dtype
            ),
            "contact_probs": pooled_contact_probs.to(
                device=target_device, dtype=contact_probs.dtype
            ),
            "token_asym_id": input_feature_dict["residue_level_asym_id"].to(
                device=target_device
            ),
            "token_has_frame": input_feature_dict["residue_level_has_frame"].to(
                device=target_device
            ),
            "atom_to_token_idx": input_feature_dict[
                "residue_level_atom_to_token_idx"
            ].to(device=target_device),
        }

    def _shape_comp_config_root(self) -> Any:
        return self.configs.confidence

    def _shape_comp_effective_weight(self, weight_name: str) -> float:
        config_root = self._shape_comp_config_root()
        shape_comp_configs = config_root.shape_comp
        alpha_shape_comp = config_root.weight.alpha_shape_comp
        return float(alpha_shape_comp) * float(getattr(shape_comp_configs, weight_name))

    def _should_store_shape_comp_pair_map(self) -> bool:
        shape_comp_configs = self._shape_comp_config_root().shape_comp
        # Pair maps are O(N_sample * N_token^2), so keep them only for debug output.
        return bool(shape_comp_configs.debug_pair_map)

    def _should_compute_shape_comp(self) -> bool:
        shape_comp_configs = self._shape_comp_config_root().shape_comp
        return bool(
            self._shape_comp_effective_weight("pair_weight") > 0
            or self._shape_comp_effective_weight("token_weight") > 0
            or self._shape_comp_effective_weight("global_weight") > 0
            or shape_comp_configs.debug_pair_map
        )

    def add_shape_complementarity_predictions(
        self,
        pred_dict: dict[str, torch.Tensor],
        input_feature_dict: dict[str, Any],
        coordinate: torch.Tensor,
        label_dict: Optional[dict[str, Any]] = None,
    ) -> None:
        if not self._should_compute_shape_comp():
            return

        keep_pair_map = self._should_store_shape_comp_pair_map()
        pred_dict["shape_comp_uses_structural_tokens"] = torch.tensor(
            [int("residue_level_token_index" in input_feature_dict)],
            dtype=torch.long,
            device=coordinate.device,
        )
        shape_comp_configs = self._shape_comp_config_root().shape_comp
        shape_comp = autocasting_disable_decorator(True)(
            compute_shape_complementarity_fields
        )(
            coordinate=coordinate,
            feat_dict=input_feature_dict,
            atom_mask=get_shape_comp_atom_mask(
                feat_dict=input_feature_dict,
                label_dict=label_dict,
            ),
            return_pair_map=keep_pair_map,
            **shape_comp_configs,
        )
        pred_dict.update(
            build_shape_comp_pred_outputs(
                shape_comp=shape_comp,
                keep_pair_map=keep_pair_map,
            )
        )

    def get_pairformer_output(
        self,
        input_feature_dict: dict[str, Any],
        N_cycle: int,
        chunk_size: Optional[int] = None,
        enable_grad_last_cycle: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """
        The forward pass from the input to pairformer output

        Args:
            input_feature_dict (dict[str, Any]): input features
            N_cycle (int): number of cycles
            chunk_size (Optional[int]): Chunk size for memory-efficient operations. Defaults to None.
            enable_grad_last_cycle (bool): Whether gradients are enabled on the final
                recycling cycle. Defaults to False.

        Returns:
            Tuple[torch.Tensor, ...]: s_inputs, s, z
        """
        # Line 1-5
        s_inputs = self.input_embedder(
            input_feature_dict, chunk_size=chunk_size
        )  # [..., N_token, 449]
        constraint_feature = input_feature_dict.get("constraint_feature")
        z_constraint = None
        if hasattr(self, "constraint_embedder"):
            z_constraint = self.constraint_embedder(
                constraint_feature_dict=constraint_feature
            )
        elif constraint_feature is not None:
            raise ValueError(
                "distance_constraint needs a model with the constraint embedder "
                "(opendde_v2)."
            )

        s_init = self.linear_no_bias_sinit(s_inputs)  # [..., N_token, c_s]
        z_init = (
            self.linear_no_bias_zinit1(s_init)[..., None, :]
            + self.linear_no_bias_zinit2(s_init)[..., None, :, :]
        )  # [..., N_token, N_token, c_z]
        z_init = z_init + self.relative_position_encoding(input_feature_dict["relp"])
        z_init = z_init + self.linear_no_bias_token_bond(
            input_feature_dict["token_bonds"].unsqueeze(dim=-1)
        )
        if z_constraint is not None:
            z_init = z_init + z_constraint
        # Line 6
        z = torch.zeros_like(z_init)
        s = torch.zeros_like(s_init)

        # Line 7-13 recycling
        grad_last_cycle = bool(enable_grad_last_cycle) and torch.is_grad_enabled()
        for cycle_no in range(N_cycle):
            with torch.set_grad_enabled(grad_last_cycle and cycle_no == (N_cycle - 1)):
                z = z_init + self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z))
                if self.template_embedder.n_blocks > 0:
                    z = z + self.template_embedder(
                        input_feature_dict,
                        z,
                        triangle_multiplicative=self.configs.triangle_multiplicative,
                        triangle_attention=self.configs.triangle_attention,
                        chunk_size=chunk_size,
                    )
                z = self.msa_module(
                    input_feature_dict,
                    z,
                    s_inputs,
                    pair_mask=None,
                    triangle_multiplicative=self.configs.triangle_multiplicative,
                    triangle_attention=self.configs.triangle_attention,
                    chunk_size=chunk_size,
                )
                s = s_init + self.linear_no_bias_s(self.layernorm_s(s))
                s, z = self.pairformer_stack(
                    s,
                    z,
                    pair_mask=None,
                    triangle_multiplicative=self.configs.triangle_multiplicative,
                    triangle_attention=self.configs.triangle_attention,
                    chunk_size=chunk_size,
                )

        return s_inputs, s, z

    def run_sample_diffusion_stage(
        self,
        *,
        pred_dict: dict[str, Any],
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        cache: dict[str, Any],
        N_sample: int,
        noise_schedule: Any,
        chunk_size: Optional[int],
    ) -> torch.Tensor:
        rollout_seed = input_feature_dict.get("inference_seed")
        if isinstance(rollout_seed, torch.Tensor):
            rollout_seed = int(rollout_seed.detach().cpu().item())
        elif rollout_seed is not None:
            rollout_seed = int(rollout_seed)
        pred_dict["coordinate"] = self.sample_diffusion(
            denoise_net=self.diffusion_module,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s,
            z_trunk=None if cache["pair_z"] is not None else z,
            pair_z=cache["pair_z"],
            p_lm=cache["p_lm/c_l"][0],
            c_l=cache["p_lm/c_l"][1],
            N_sample=N_sample,
            noise_schedule=noise_schedule,
            attn_chunk_size=chunk_size,
            diffusion_chunk_size=self.configs.infer_setting.sample_diffusion_chunk_size,
            enable_efficient_fusion=self.enable_efficient_fusion,
            rollout_seed=rollout_seed,
        )
        return pred_dict["coordinate"]

    def sample_diffusion(
        self,
        attn_chunk_size: Optional[int] = None,
        diffusion_chunk_size: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        """
        Samples diffusion process based on the provided configurations.

        Args:
            attn_chunk_size (Optional[int]): Token chunk size used inside attention-style blocks.
            diffusion_chunk_size (Optional[int]): Chunk size used to split diffusion samples.

        Returns:
            torch.Tensor: The result of the diffusion sampling process.
        """
        _configs = {
            key: self.configs.sample_diffusion.get(key)
            for key in [
                "gamma0",
                "gamma_min",
                "noise_scale_lambda",
                "step_scale_eta",
            ]
        }
        sample_diffusion_configs = self.configs.sample_diffusion.to_dict()
        _configs.update(
            {
                "attn_chunk_size": attn_chunk_size,
                "diffusion_chunk_size": diffusion_chunk_size,
                "guidance_configs": sample_diffusion_configs.get("guidance"),
            }
        )
        return autocasting_disable_decorator(self.configs.skip_amp.sample_diffusion)(
            sample_diffusion
        )(**_configs, **kwargs)

    def prepare_diffusion_cache(
        self,
        *,
        input_feature_dict: dict[str, Any],
        z: torch.Tensor,
    ) -> dict[str, Any]:
        cache: dict[str, Any] = {}
        if self.enable_diffusion_shared_vars_cache:
            cache["pair_z"] = autocasting_disable_decorator(
                self.configs.skip_amp.sample_diffusion
            )(self.diffusion_module.diffusion_conditioning.prepare_cache)(
                input_feature_dict["relp"], z
            )
            cache["p_lm/c_l"] = autocasting_disable_decorator(
                self.configs.skip_amp.sample_diffusion
            )(self.diffusion_module.atom_attention_encoder.prepare_cache)(
                ref_pos=input_feature_dict["ref_pos"],
                ref_charge=input_feature_dict["ref_charge"],
                ref_mask=input_feature_dict["ref_mask"],
                ref_element=input_feature_dict["ref_element"],
                ref_atom_name_chars=input_feature_dict["ref_atom_name_chars"],
                atom_to_token_idx=input_feature_dict["atom_to_token_idx"],
                d_lm=input_feature_dict["d_lm"],
                v_lm=input_feature_dict["v_lm"],
                pad_info=input_feature_dict["pad_info"],
                r_l=True,
                z=cache["pair_z"],
            )
        else:
            cache["pair_z"] = None
            cache["p_lm/c_l"] = [None, None]
        return cache

    def compute_distogram_contact_probs(
        self, pair_z: torch.Tensor
    ) -> Optional[torch.Tensor]:
        bin_params = sample_confidence.get_bin_params(self.configs.confidence.distogram)
        return sample_confidence.compute_contact_prob(
            distogram_logits=self.distogram_head(pair_z),
            **bin_params,
        )

    def run_distogram_contact_stage(
        self,
        *,
        pred_dict: dict[str, Any],
        pair_z: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        pred_dict["contact_probs"] = autocasting_disable_decorator(True)(
            self.compute_distogram_contact_probs
        )(pair_z)
        return pred_dict["contact_probs"]

    def run_confidence_head(self, *args: Any, **kwargs: Any) -> Any:
        """
        Runs the confidence head with optional automatic mixed precision (AMP) disabled.

        Returns:
            Any: The output of the confidence head.
        """
        return autocasting_disable_decorator(self.configs.skip_amp.confidence_head)(
            self.confidence_head
        )(*args, **kwargs)

    def run_confidence_head_stage(
        self,
        *,
        pred_dict: dict[str, Any],
        input_feature_dict: dict[str, Any],
        s_inputs: torch.Tensor,
        s_trunk: torch.Tensor,
        z_trunk: torch.Tensor,
        pair_mask: Optional[torch.Tensor],
        x_pred_coords: torch.Tensor,
        triangle_multiplicative: str,
        triangle_attention: str,
        chunk_size: Optional[int],
    ) -> tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        plddt, pae, pde, resolved = self.run_confidence_head(
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s_trunk=s_trunk,
            z_trunk=z_trunk,
            pair_mask=pair_mask,
            x_pred_coords=x_pred_coords,
            triangle_multiplicative=triangle_multiplicative,
            triangle_attention=triangle_attention,
            chunk_size=chunk_size,
        )
        self.update_confidence_predictions(
            pred_dict=pred_dict,
            plddt=plddt,
            pae=pae,
            pde=pde,
            resolved=resolved,
        )
        return plddt, pae, pde, resolved

    @staticmethod
    def update_confidence_predictions(
        pred_dict: dict[str, Any],
        plddt: Optional[torch.Tensor],
        pae: Optional[torch.Tensor],
        pde: Optional[torch.Tensor],
        resolved: Optional[torch.Tensor],
    ) -> None:
        for key, value in {
            "plddt": plddt,
            "pae": pae,
            "pde": pde,
            "resolved": resolved,
        }.items():
            if value is not None:
                pred_dict[key] = value

    @staticmethod
    def replace_public_pair_logits_with_residue_level(
        pred_dict: dict[str, Any],
        residue_confidence_inputs: dict[str, torch.Tensor],
    ) -> None:
        if (
            pred_dict["pae"].shape[-3]
            == residue_confidence_inputs["pae_logits"].shape[-3]
            and pred_dict["pae"].shape[-2]
            == residue_confidence_inputs["pae_logits"].shape[-2]
        ):
            pred_dict["pae"] = residue_confidence_inputs["pae_logits"]
            pred_dict["pde"] = residue_confidence_inputs["pde_logits"]
        else:
            pred_dict["structural_pae"] = pred_dict["pae"]
            pred_dict["structural_pde"] = pred_dict["pde"]
            pred_dict["pae"] = residue_confidence_inputs["pae_logits"]
            pred_dict["pde"] = residue_confidence_inputs["pde_logits"]
        pred_dict["contact_probs"] = residue_confidence_inputs["contact_probs"]
        pred_dict.pop("per_sample_contact_probs", None)

    def finish_predictions(
        self,
        *,
        pred_dict: dict[str, Any],
        input_feature_dict: dict[str, Any],
        pair_input_feature_dict: dict[str, Any],
        N_cycle: int,
        label_dict: Optional[dict[str, Any]],
        is_inference: bool,
    ) -> dict[str, Any]:
        """Shape complementarity, residue-level pair confidence and confidence summaries.

        Evaluation also scores clashes and the labelled ligand; inference returns
        the summaries on the CPU, with per-atom data when ``need_atom_confidence``.
        """
        self.add_shape_complementarity_predictions(
            pred_dict=pred_dict,
            input_feature_dict=pair_input_feature_dict,
            coordinate=pred_dict["coordinate"],
            label_dict=label_dict,
        )
        residue_confidence_inputs = self.get_residue_level_confidence_inputs(
            input_feature_dict=pair_input_feature_dict,
            pae_logits=pred_dict["pae"],
            pde_logits=pred_dict["pde"],
            contact_probs=pred_dict.get(
                "per_sample_contact_probs", pred_dict["contact_probs"]
            ),
            target_device=pred_dict["plddt"].device,
        )
        self.replace_public_pair_logits_with_residue_level(
            pred_dict=pred_dict,
            residue_confidence_inputs=residue_confidence_inputs,
        )
        (
            pred_dict["summary_confidence"],
            pred_dict["full_data"],
        ) = autocasting_disable_decorator(True)(
            sample_confidence.compute_full_data_and_summary
        )(
            configs=self.configs,
            pae_logits=residue_confidence_inputs["pae_logits"],
            plddt_logits=pred_dict["plddt"],
            pde_logits=residue_confidence_inputs["pde_logits"],
            contact_probs=residue_confidence_inputs["contact_probs"],
            token_asym_id=residue_confidence_inputs["token_asym_id"],
            token_has_frame=residue_confidence_inputs["token_has_frame"],
            atom_coordinate=pred_dict["coordinate"],
            atom_to_token_idx=residue_confidence_inputs["atom_to_token_idx"],
            atom_is_polymer=1 - input_feature_dict["is_ligand"],
            N_recycle=N_cycle,
            interested_atom_mask=(
                None if label_dict is None else label_dict.get("interested_ligand_mask")
            ),
            return_full_data=is_inference
            and bool(getattr(self.configs, "need_atom_confidence", False)),
            mol_id=None if is_inference else input_feature_dict["mol_id"],
            elements_one_hot=None
            if is_inference
            else input_feature_dict["ref_element"],
            offload_to_cpu=is_inference,
        )
        return pred_dict

    def _get_dynamic_chunk_size(self, N_token: int) -> Optional[int]:
        """
        Get dynamic chunk_size based on token count

        Args:
            N_token (int): Number of tokens

        Returns:
            Optional[int]: Optimal chunk_size for the given token count
        """
        if not hasattr(self.configs.infer_setting, "chunk_size_thresholds"):
            return self.configs.infer_setting.chunk_size

        thresholds = self.configs.infer_setting.chunk_size_thresholds

        # Convert string keys to integers and sort in ascending order
        threshold_pairs = [(int(k), v) for k, v in thresholds.items()]
        sorted_thresholds = sorted(threshold_pairs, key=lambda x: x[0])

        # Find the appropriate chunk_size for the given token count
        for threshold, chunk_size in sorted_thresholds:
            if N_token <= threshold:
                return None if chunk_size == -1 else chunk_size

        # For token counts larger than the largest threshold, use smallest chunk_size
        return 32  # extreme case for very large proteins

    def _trunk_with_cache(
        self,
        input_feature_dict: dict[str, Any],
        N_cycle: int,
        chunk_size: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """get_pairformer_output with an optional on-disk cache of its result
        (OPENDDE_TRUNK_CACHE=<dir>, OPENDDE_TRUNK_CACHE_MODE=r|w|rw).

        The trunk does not read any TFG guidance feature (user_* or
        _TFG_ONLY_FEATURES), so the cache key hashes every other input tensor
        plus N_cycle before the trunk runs. Entries the trunk adds to
        input_feature_dict (d_lm, v_lm, pad_info, ...) are stored and restored
        alongside (s_inputs, s, z).
        """
        cache_dir = os.environ.get("OPENDDE_TRUNK_CACHE")
        if not cache_dir or getattr(self, "N_model_seed", 1) > 1:
            return self.get_pairformer_output(
                input_feature_dict=input_feature_dict,
                N_cycle=N_cycle,
                chunk_size=chunk_size,
            )

        mode = os.environ.get("OPENDDE_TRUNK_CACHE_MODE", "rw")
        if mode not in ("r", "w", "rw"):
            raise ValueError("OPENDDE_TRUNK_CACHE_MODE must be r, w or rw")
        h = hashlib.sha256()
        h.update(("cycle=%d;" % N_cycle).encode())
        for k in sorted(input_feature_dict.keys()):
            v = input_feature_dict[k]
            if (
                k.startswith("user_")
                or k in _TFG_ONLY_FEATURES
                or not torch.is_tensor(v)
            ):
                continue
            h.update(k.encode())
            h.update(str(tuple(v.shape)).encode())
            h.update(str(v.dtype).encode())
            h.update(
                v.detach()
                .cpu()
                .contiguous()
                .reshape(-1)
                .view(torch.uint8)
                .numpy()
                .tobytes()
                if v.numel()
                else b""
            )
        key = h.hexdigest()[:32]
        if os.environ.get("OPENDDE_TRUNK_CACHE_DEBUG") == "1":
            dbg = {}
            for k in sorted(input_feature_dict.keys()):
                v = input_feature_dict[k]
                if torch.is_tensor(v):
                    dbg[k] = (
                        hashlib.sha256(
                            v.detach()
                            .cpu()
                            .contiguous()
                            .reshape(-1)
                            .view(torch.uint8)
                            .numpy()
                            .tobytes()
                        ).hexdigest()[:8]
                        if v.numel()
                        else "empty"
                    )
                else:
                    dbg[k] = "nontensor:" + type(v).__name__
            logger.info("TRUNK_CACHE_DEBUG key=%s %s", key, json.dumps(dbg))
            if os.environ.get("OPENDDE_TRUNK_ONLY") == "1":
                raise RuntimeError("TRUNK_ONLY: stopped after the cache key")
        path = os.path.join(cache_dir, key + ".pt")
        dev = input_feature_dict["residue_index"].device

        def _to(x, device):
            if torch.is_tensor(x):
                return x.to(device)
            if isinstance(x, dict):
                return {a: _to(b, device) for a, b in x.items()}
            if isinstance(x, (list, tuple)):
                return type(x)(_to(b, device) for b in x)
            return x

        if "r" in mode and os.path.exists(path):
            t0 = time.time()
            try:
                blob = torch.load(path, map_location="cpu", weights_only=False)
                s_inputs, s, z = _to(blob["out"], dev)
                restored = {k: _to(v, dev) for k, v in blob["new_keys"].items()}
            except (
                Exception
            ) as exc:  # a damaged or incompatible file must not stop the run
                logger.warning(
                    "TRUNK_CACHE unreadable key=%s (%r); recomputing", key, exc
                )
            else:
                input_feature_dict.update(restored)
                logger.info("TRUNK_CACHE hit key=%s load=%.2fs", key, time.time() - t0)
                return s_inputs, s, z
        keys_before = set(input_feature_dict.keys())
        out = self.get_pairformer_output(
            input_feature_dict=input_feature_dict,
            N_cycle=N_cycle,
            chunk_size=chunk_size,
        )
        if "w" in mode:
            t0 = time.time()
            tmp = path + ".tmp%d" % os.getpid()
            try:
                os.makedirs(cache_dir, exist_ok=True)
                new_keys = {
                    k: _to(input_feature_dict[k], "cpu")
                    for k in input_feature_dict
                    if k not in keys_before
                }
                torch.save({"out": _to(tuple(out), "cpu"), "new_keys": new_keys}, tmp)
                os.replace(tmp, path)
            except Exception as exc:  # the trunk result is already in hand: a full disk must not discard it
                logger.warning("TRUNK_CACHE not saved key=%s (%r)", key, exc)
                if os.path.exists(tmp):
                    os.remove(tmp)
            else:
                logger.info(
                    "TRUNK_CACHE saved key=%s new_keys=%s save=%.2fs",
                    key,
                    sorted(new_keys),
                    time.time() - t0,
                )
        return out

    def main_inference_loop(
        self,
        input_feature_dict: dict[str, Any],
        N_cycle: int,
        chunk_size: Optional[int] = 4,
    ) -> tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
        """
        Inference forward: trunk, diffusion sampling, confidence.

        Returns:
            tuple[dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]: Prediction, log, and time dictionaries.
        """
        step_st = time.time()
        N_token = input_feature_dict["residue_index"].shape[-1]

        # With dynamic chunking the token count picks the chunk size.
        dynamic_chunk_size = (
            hasattr(self.configs.infer_setting, "dynamic_chunk_size")
            and self.configs.infer_setting.dynamic_chunk_size
        )
        if dynamic_chunk_size:
            chunk_size = self._get_dynamic_chunk_size(N_token)

        log_dict = {}
        pred_dict = {}
        time_tracker = {}
        s_inputs, s, z = self._trunk_with_cache(
            input_feature_dict=input_feature_dict,
            N_cycle=N_cycle,
            chunk_size=chunk_size,
        )
        residue_input_feature_dict = input_feature_dict
        residue_s_inputs, residue_s, residue_z = s_inputs, s, z
        structural_chunk_size = chunk_size
        if self.enable_structural_token_expansion and dynamic_chunk_size:
            structural_chunk_size = self._get_dynamic_chunk_size(
                input_feature_dict["parent_residue_idx"].shape[-1]
            )
        input_feature_dict, s_inputs, s, z = self.expand_to_structural_tokens(
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s=s,
            z=z,
            chunk_size=structural_chunk_size,
        )
        (
            pair_input_feature_dict,
            pair_s_inputs,
            pair_s,
            pair_z,
        ) = self.select_pair_output_branch(
            residue_feature_dict=residue_input_feature_dict,
            residue_s_inputs=residue_s_inputs,
            residue_s=residue_s,
            residue_z=residue_z,
            structural_feature_dict=input_feature_dict,
            structural_s_inputs=s_inputs,
            structural_s=s,
            structural_z=z,
        )
        del residue_input_feature_dict, residue_s_inputs, residue_s, residue_z
        if dynamic_chunk_size:
            chunk_size = structural_chunk_size

        keys_to_delete = []
        for key in input_feature_dict.keys():
            if "template_" in key or key in [
                "msa",
                "has_deletion",
                "deletion_value",
                "profile",
                "deletion_mean",
            ]:
                keys_to_delete.append(key)

        for key in keys_to_delete:
            del input_feature_dict[key]
        step_trunk = time.time()
        time_tracker.update({"pairformer": step_trunk - step_st})
        # Sample diffusion
        # [..., N_sample, N_atom, 3]
        N_sample = self.configs.sample_diffusion["N_sample"]
        N_step = self.configs.sample_diffusion["N_step"]

        noise_schedule = self.inference_noise_scheduler(
            N_step=N_step,
            device=s_inputs.device,
            dtype=s_inputs.dtype,
        )
        cache = self.prepare_diffusion_cache(
            input_feature_dict=input_feature_dict,
            z=z,
        )
        self.run_sample_diffusion_stage(
            pred_dict=pred_dict,
            input_feature_dict=input_feature_dict,
            s_inputs=s_inputs,
            s=s,
            z=z,
            cache=cache,
            N_sample=N_sample,
            noise_schedule=noise_schedule,
            chunk_size=chunk_size,
        )
        del cache

        step_diffusion = time.time()
        time_tracker.update({"diffusion": step_diffusion - step_trunk})
        # Distogram contact probabilities are the only public output needed here.
        self.run_distogram_contact_stage(
            pred_dict=pred_dict,
            pair_z=pair_z,
        )  # [N_token, N_token]

        # Confidence logits
        self.run_confidence_head_stage(
            pred_dict=pred_dict,
            input_feature_dict=pair_input_feature_dict,
            s_inputs=pair_s_inputs,
            s_trunk=pair_s,
            z_trunk=pair_z,
            pair_mask=None,
            x_pred_coords=pred_dict["coordinate"],
            triangle_multiplicative=self.configs.triangle_multiplicative,
            triangle_attention=self.configs.triangle_attention,
            chunk_size=chunk_size,
        )
        step_confidence = time.time()
        time_tracker.update({"confidence": step_confidence - step_diffusion})
        time_tracker.update({"model_forward": time.time() - step_st})
        self.finish_predictions(
            pred_dict=pred_dict,
            input_feature_dict=input_feature_dict,
            pair_input_feature_dict=pair_input_feature_dict,
            N_cycle=N_cycle,
            label_dict=None,
            is_inference=True,
        )
        return pred_dict, log_dict, time_tracker

    def forward(
        self,
        input_feature_dict: dict[str, Any],
        label_full_dict: Optional[dict[str, Any]] = None,
        label_dict: Optional[dict[str, Any]] = None,
        mode: str = "inference",
    ) -> tuple[dict[str, torch.Tensor], Optional[dict[str, Any]], dict[str, Any]]:
        """Run one inference forward pass with this model's TF32 policy scoped to the call."""

        # Minimal embedded/test model objects may intentionally omit the
        # inference-only policy field. In that case preserve the host's active
        # matmul policy rather than inventing a new one.
        enable_tf32 = getattr(
            self.configs,
            "enable_tf32",
            torch.backends.cuda.matmul.allow_tf32,
        )
        with _tf32_runtime_scope(enable_tf32):
            return OpenDDE._forward_impl(
                self,
                input_feature_dict=input_feature_dict,
                label_full_dict=label_full_dict,
                label_dict=label_dict,
                mode=mode,
            )

    def _forward_impl(
        self,
        input_feature_dict: dict[str, Any],
        label_full_dict: Optional[dict[str, Any]] = None,
        label_dict: Optional[dict[str, Any]] = None,
        mode: str = "inference",
    ) -> tuple[dict[str, torch.Tensor], Optional[dict[str, Any]], dict[str, Any]]:
        """
        Forward pass for structure prediction.

        Args:
            input_feature_dict (dict[str, Any]): Input features dictionary.
            label_full_dict: Unused; kept for call compatibility.
            label_dict: Unused; kept for call compatibility.
            mode: Must be "inference".

        Returns:
            tuple[dict[str, torch.Tensor], Optional[dict[str, Any]], dict[str, Any]]:
                Prediction, ignored label dictionary, and log dictionary.
        """
        del label_full_dict
        if mode != "inference":
            raise ValueError(f"Unsupported OpenDDE mode: {mode!r}")

        input_feature_dict = update_input_feature_dict(
            self.relative_position_encoding.generate_relp(input_feature_dict)
        )
        pred_dict, log_dict, time_tracker = self.main_inference_loop(
            input_feature_dict=input_feature_dict,
            N_cycle=self.N_cycle,
            chunk_size=self.configs.infer_setting.chunk_size,
        )
        log_dict.update({"time": time_tracker})

        return pred_dict, label_dict, log_dict
