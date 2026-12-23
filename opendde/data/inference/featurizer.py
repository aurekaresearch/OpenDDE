# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
import logging
import os
import warnings
from typing import Any

import numpy as np
import torch
from biotite.structure import AtomArray

from opendde.data.constants import STD_RESIDUES
from opendde.data.core import ccd
from opendde.data.design.model_view import sanitize_masked_external_features
from opendde.data.inference.json_to_feature import SampleDictToFeatures
from opendde.data.msa.msa_featurizer import InferenceMSAFeaturizer
from opendde.data.template.template_featurizer import InferenceTemplateFeaturizer
from opendde.data.template.template_utils import TemplateHitFeaturizer
from opendde.data.utils import data_type_transform, make_dummy_feature
from opendde.utils.torch_utils import dict_to_tensor

logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore", module="biotite")


class InferenceFeaturizer:
    """Turns one inference JSON job into model input features."""

    def __init__(self, configs: Any) -> None:
        self.configs = configs
        self.use_msa = configs.use_msa
        self.msa_pair_as_unpair = configs.get("msa_pair_as_unpair", True)
        self.use_rna_msa = configs.get("use_rna_msa", True)
        self.use_template = configs.get("use_template", True)
        ccd.set_ccd_cache_paths(
            components_file=configs.data.ccd_components_file,
            rdkit_mol_pkl=configs.data.ccd_components_rdkit_mol_file,
        )
        if self.use_template:
            template_mmcif_dir = configs.data.template.prot_template_mmcif_dir
            fetch_remote = configs.data.template.get("fetch_remote", True)
            if not fetch_remote:
                assert template_mmcif_dir is not None and os.path.exists(
                    template_mmcif_dir
                ), (
                    "Inference with template depends on the mmcif directory.\n"
                    "The mmcif directory containing cif files should be placed under $OPENDDE_ROOT_DIR/search_database/mmcif.\n"
                    "You can download it from PDB https://www.wwpdb.org/ftp/pdb-ftp-sites or\n"
                    "refer to scripts/download_opendde_data.sh to download inference dependency files, "
                    "set use_template=false for inference, or set data.template.fetch_remote=true "
                    "to download mmCIF files on demand from PDBe."
                )
            else:
                if template_mmcif_dir:
                    os.makedirs(template_mmcif_dir, exist_ok=True)
            self.online_template_featurizer = TemplateHitFeaturizer(
                mmcif_dir=configs.data.template.prot_template_mmcif_dir,
                template_cache_dir=configs.data.template.prot_template_cache_dir,
                max_hits=4,
                kalign_binary_path=configs.data.template.kalign_binary_path,
                max_template_date="2021-09-30",
                release_dates_path=configs.data.template.release_dates_path,
                obsolete_pdbs_path=configs.data.template.obsolete_pdbs_path,
                _shuffle_top_k_prefiltered=None,
                _max_template_candidates_num=20,
                fetch_remote=fetch_remote,
            )
        else:
            self.online_template_featurizer = None

    def featurize(
        self, single_sample_dict: dict[str, Any]
    ) -> tuple[dict[str, Any], AtomArray]:
        """The model input of one job and its atom array.

        Returns ``{"input_feature_dict", "N_asym", "N_token", "N_atom", "N_msa",
        "entity_poly_type"}`` and the AtomArray the predictions are written with.
        """
        sample_diffusion_config = self.configs.sample_diffusion
        sample_diffusion_dict = sample_diffusion_config.to_dict()
        guidance_config = sample_diffusion_dict.get("guidance") or {}
        need_geometry_features = bool(guidance_config.get("enable", False))
        sample2feat = SampleDictToFeatures(
            single_sample_dict,
            extract_features_for_tfg=need_geometry_features,
        )
        features_dict, atom_array, token_array = sample2feat.get_feature_dict()
        features_dict["distogram_rep_atom_mask"] = torch.Tensor(
            atom_array.distogram_rep_atom_mask
        ).long()
        entity_poly_type_and_seqs = (
            sample2feat.entity_poly_type_and_seqs
        )  # we include ligand as well
        msa_features = (
            InferenceMSAFeaturizer.make_msa_feature(
                bioassembly=single_sample_dict["sequences"],
                atom_array=atom_array,
                msa_pair_as_unpair=self.msa_pair_as_unpair,
                use_rna_msa=self.use_rna_msa,
            )
            if self.use_msa
            else {}
        )
        template_features = InferenceTemplateFeaturizer.make_template_feature(
            bioassembly=single_sample_dict["sequences"],
            atom_array=atom_array,
            use_template=self.use_template,
            online_template_featurizer=self.online_template_featurizer,
        )
        # Make dummy features for not implemented features
        dummy_feats = []
        if len(template_features) == 0:
            dummy_feats.append("template")
        else:
            template_features = dict_to_tensor(template_features)
            features_dict.update(template_features)
        if len(msa_features) == 0:
            dummy_feats.append("msa")
        else:
            msa_features = dict_to_tensor(msa_features)
            features_dict.update(msa_features)
        features_dict = make_dummy_feature(
            features_dict=features_dict,
            dummy_feats=dummy_feats,
        )

        # v1 used one gap row followed by zero padding when templates were disabled.
        if not self.use_template and self.configs.get("model_name") == "opendde_v1":
            features_dict["template_aatype"][1:] = 0

        # Transform to right data type
        feat = data_type_transform(feat_or_label_dict=features_dict)
        centre_atoms = atom_array[
            np.asarray(token_array.get_annotation("centre_atom_index"))
        ]
        masked = torch.from_numpy(
            np.isin(centre_atoms.res_name, ("UNK", "N", "DN"))
            & np.isin(centre_atoms.mol_type, ("protein", "rna", "dna"))
        )
        if masked.any():
            unknown_id = torch.zeros(len(masked), dtype=torch.long)
            unknown_id[masked] = torch.tensor(
                [STD_RESIDUES[name] for name in centre_atoms.res_name[masked.numpy()]],
                dtype=torch.long,
            )
            sanitize_masked_external_features(feat, masked, unknown_id)

        data = {
            "input_feature_dict": feat,
            "N_asym": len(torch.unique(feat["asym_id"])),
            "N_token": feat["token_index"].shape[0],
            "N_atom": feat["atom_to_token_idx"].shape[0],
            "N_msa": feat["msa"].shape[0],
            "entity_poly_type": entity_poly_type_and_seqs["entity_poly_type"],
        }
        return data, atom_array
