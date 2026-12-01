#!/usr/bin/env python3

import argparse
import gc
import json
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from opendde.data.constants import (
    RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX,
    EvaluationChainInterface,
)
from opendde.data.core import ccd
from opendde.data.core.featurizer import Featurizer
from opendde.data.inference.json_to_feature import SampleDictToFeatures
from opendde.data.template.template_featurizer import Templates
from opendde.data.template.template_utils import (
    DistogramFeaturesConfig,
    TemplateFeatures,
)


def bench(fn: Callable[[], object], warmup: int, repeat: int) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeat):
        gc.collect()
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def report(name: str, old_t: float, new_t: float) -> None:
    factor = old_t / new_t if new_t > 0 else float("inf")
    pct = (old_t - new_t) / old_t * 100 if old_t > 0 else 0.0
    print(
        f"{name}: old={old_t * 1000:.3f}ms, new={new_t * 1000:.3f}ms, "
        f"speedup={factor:.2f}x, saved={pct:.1f}%"
    )


def old_encoder(encode_def_dict_or_list, input_list):
    num_keys = len(encode_def_dict_or_list)
    if isinstance(encode_def_dict_or_list, dict):
        items = encode_def_dict_or_list.items()
    else:
        items = ((key, idx) for idx, key in enumerate(encode_def_dict_or_list))
    onehot_dict = {key: [int(i == idx) for i in range(num_keys)] for key, idx in items}
    return torch.Tensor([onehot_dict[item] for item in input_list])


def old_ref_atom_name_chars_encoded(atom_names):
    onehot_dict = {}
    for index, key in enumerate(range(64)):
        onehot = [0] * 64
        onehot[index] = 1
        onehot_dict[key] = onehot
    mol_encode = []
    for atom_name in atom_names:
        atom_encode = []
        for name_str in atom_name.ljust(4):
            atom_encode.append(onehot_dict[ord(name_str) - 32])
        mol_encode.append(atom_encode)
    return torch.Tensor(mol_encode)


def old_dgram_from_positions(positions, config):
    lower_breaks = np.linspace(config.min_bin, config.max_bin, config.num_bins)
    lower_breaks = np.square(lower_breaks)
    upper_breaks = np.concatenate(
        [lower_breaks[1:], np.array([1e8], dtype=np.float32)], axis=-1
    )
    dist2 = np.sum(
        np.square(
            np.expand_dims(positions, axis=-2) - np.expand_dims(positions, axis=-3)
        ),
        axis=-1,
        keepdims=True,
    )
    return (dist2 > lower_breaks).astype(np.float32) * (dist2 < upper_breaks).astype(
        np.float32
    )


def old_compute_template_unit_vector(aatype, atom_positions, atom_mask, epsilon=1e-6):
    backbone_indices = RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX[aatype, 0]
    c_idx = backbone_indices[:, 0]
    ca_idx = backbone_indices[:, 1]
    n_idx = backbone_indices[:, 2]
    res_indices = np.arange(aatype.shape[0])
    c_pos = atom_positions[res_indices, c_idx]
    ca_pos = atom_positions[res_indices, ca_idx]
    n_pos = atom_positions[res_indices, n_idx]
    c_mask = atom_mask[res_indices, c_idx]
    ca_mask = atom_mask[res_indices, ca_idx]
    n_mask = atom_mask[res_indices, n_idx]
    mask = (c_mask * ca_mask * n_mask).astype(np.float32)
    v1 = c_pos - ca_pos
    v2 = n_pos - ca_pos
    e1 = v1 / (np.linalg.norm(v1, axis=-1, keepdims=True) + epsilon)
    e2 = v2 - np.sum(v2 * e1, axis=-1, keepdims=True) * e1
    e2 = e2 / (np.linalg.norm(e2, axis=-1, keepdims=True) + epsilon)
    e3 = np.cross(e1, e2)
    diff = ca_pos[None, :, :] - ca_pos[:, None, :]
    ux = np.sum(e1[:, None, :] * diff, axis=-1)
    uy = np.sum(e2[:, None, :] * diff, axis=-1)
    uz = np.sum(e3[:, None, :] * diff, axis=-1)
    unit_vector = np.stack([ux, uy, uz], axis=-1)
    uv_norm = np.linalg.norm(unit_vector, axis=-1, keepdims=True)
    unit_vector = unit_vector / (uv_norm + epsilon)
    return unit_vector, mask[:, None] * mask[None, :]


def old_templates_as_opendde_dict(tpl):
    features = tpl.as_data_dict()
    dgrams, pb_masks = [], []
    unit_vectors, bb_masks = [], []
    num_templates = tpl.aatype.shape[0]
    for i in range(num_templates):
        aatype = tpl.aatype[i]
        mask = tpl.atom_mask[i]
        pos = tpl.atom_positions[i] * mask[..., None]
        pb_pos, pb_mask = TemplateFeatures.pseudo_beta_fn(aatype, pos, mask)
        pb_mask_2d = pb_mask[:, None] * pb_mask[None, :]
        dgram = old_dgram_from_positions(
            pb_pos,
            DistogramFeaturesConfig(min_bin=3.25, max_bin=50.75, num_bins=39),
        )
        dgrams.append(dgram * pb_mask_2d[..., None])
        pb_masks.append(pb_mask_2d)
        uv, bb_mask_2d = old_compute_template_unit_vector(aatype, pos, mask)
        unit_vectors.append(uv * bb_mask_2d[..., None])
        bb_masks.append(bb_mask_2d)
    features.update(
        {
            "template_pseudo_beta_mask": np.stack(pb_masks),
            "template_distogram": np.stack(dgrams),
            "template_unit_vector": np.stack(unit_vectors),
            "template_backbone_frame_mask": np.stack(bb_masks),
        }
    )
    return features


def old_eval_type_filter(df):
    return df[df["eval_type"].apply(lambda x: x in EvaluationChainInterface)]


@contextmanager
def patch_old_hotspots():
    orig_encoder = Featurizer.encoder
    orig_ref = Featurizer.ref_atom_name_chars_encoded
    orig_dgram = TemplateFeatures.dgram_from_positions
    orig_uv = TemplateFeatures.compute_template_unit_vector
    orig_tpl = Templates.as_opendde_dict
    Featurizer.encoder = staticmethod(old_encoder)
    Featurizer.ref_atom_name_chars_encoded = staticmethod(
        old_ref_atom_name_chars_encoded
    )
    TemplateFeatures.dgram_from_positions = staticmethod(old_dgram_from_positions)
    TemplateFeatures.compute_template_unit_vector = staticmethod(
        old_compute_template_unit_vector
    )
    Templates.as_opendde_dict = old_templates_as_opendde_dict
    try:
        yield
    finally:
        Featurizer.encoder = orig_encoder
        Featurizer.ref_atom_name_chars_encoded = orig_ref
        TemplateFeatures.dgram_from_positions = orig_dgram
        TemplateFeatures.compute_template_unit_vector = orig_uv
        Templates.as_opendde_dict = orig_tpl


def configure_ccd(common_dir: Path | None) -> None:
    if common_dir is None:
        return
    ccd.COMPONENTS_FILE = str(common_dir / "components.cif")
    ccd.RKDIT_MOL_PKL = common_dir / "components.cif.rdkit_mol.pkl"


def load_sample(sample_json: Path) -> dict:
    with open(sample_json) as f:
        data = json.load(f)
    if isinstance(data, list):
        data = data[0]
    return data


def run_hotspot_benchmarks(warmup: int, repeat: int) -> None:
    rng = np.random.default_rng(0)
    restype_vocab = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdef")[:32]
    restype_input = [restype_vocab[i % len(restype_vocab)] for i in range(8192)]
    alphabet = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "))
    atom_names = [
        "".join(rng.choice(alphabet, size=rng.integers(1, 5)).tolist()).strip() or "C"
        for _ in range(40000)
    ]
    num_templates = 4
    num_res = 384
    aatype = rng.integers(0, 20, size=(num_templates, num_res), dtype=np.int32)
    atom_positions = rng.normal(size=(num_templates, num_res, 24, 3)).astype(np.float32)
    atom_mask = (rng.random(size=(num_templates, num_res, 24)) > 0.15).astype(np.int32)
    atom_mask[:, :, :3] = 1
    tpl = Templates(aatype=aatype, atom_positions=atom_positions, atom_mask=atom_mask)
    positions = atom_positions[0, :, 1, :].copy()
    config = DistogramFeaturesConfig(min_bin=3.25, max_bin=50.75, num_bins=39)
    df = pd.DataFrame(
        {
            "eval_type": rng.choice(
                list(EvaluationChainInterface) + ["other_a", "other_b", "other_c"],
                size=200000,
            )
        }
    )

    print("Hotspot benchmark setup:")
    print("  encoder tokens=8192, atom_names=40000, templates=4x384, df_rows=200000")

    report(
        "Featurizer.encoder",
        bench(lambda: old_encoder(restype_vocab, restype_input), warmup, repeat),
        bench(lambda: Featurizer.encoder(restype_vocab, restype_input), warmup, repeat),
    )
    report(
        "ref_atom_name_chars_encoded",
        bench(lambda: old_ref_atom_name_chars_encoded(atom_names), warmup, repeat),
        bench(
            lambda: Featurizer.ref_atom_name_chars_encoded(atom_names), warmup, repeat
        ),
    )
    report(
        "TemplateFeatures.dgram_from_positions",
        bench(lambda: old_dgram_from_positions(positions, config), warmup, repeat),
        bench(
            lambda: TemplateFeatures.dgram_from_positions(positions, config),
            warmup,
            repeat,
        ),
    )
    report(
        "TemplateFeatures.compute_template_unit_vector",
        bench(
            lambda: old_compute_template_unit_vector(
                aatype[0], atom_positions[0], atom_mask[0]
            ),
            warmup,
            repeat,
        ),
        bench(
            lambda: TemplateFeatures.compute_template_unit_vector(
                aatype[0], atom_positions[0], atom_mask[0]
            ),
            warmup,
            repeat,
        ),
    )
    report(
        "Templates.as_opendde_dict",
        bench(lambda: old_templates_as_opendde_dict(tpl), 1, 5),
        bench(lambda: tpl.as_opendde_dict(), 1, 5),
    )
    report(
        "dataset eval_type filter",
        bench(lambda: old_eval_type_filter(df), warmup, repeat),
        bench(
            lambda: df[df["eval_type"].isin(EvaluationChainInterface)], warmup, repeat
        ),
    )


def run_end_to_end_benchmark(sample_json: Path, warmup: int, repeat: int) -> None:
    sample = load_sample(sample_json)

    def run_current():
        return SampleDictToFeatures(sample).get_feature_dict()

    def run_old():
        with patch_old_hotspots():
            return SampleDictToFeatures(sample).get_feature_dict()

    # Warm the CCD caches and verify functional parity at a coarse level.
    old_feat, old_atom_array, old_token_array = run_old()
    new_feat, new_atom_array, new_token_array = run_current()
    assert len(old_atom_array) == len(new_atom_array)
    assert len(old_token_array) == len(new_token_array)
    assert set(old_feat.keys()) == set(new_feat.keys())

    old_t = bench(run_old, warmup, repeat)
    new_t = bench(run_current, warmup, repeat)

    print("End-to-end SampleDictToFeatures benchmark:")
    print(f"  sample_json={sample_json}")
    print(
        f"  atoms={len(new_atom_array)}, tokens={len(new_token_array)}, "
        f"feature_keys={len(new_feat)}"
    )
    report("SampleDictToFeatures.get_feature_dict", old_t, new_t)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sample-json",
        type=Path,
        default=REPO_ROOT / "examples" / "input.json",
    )
    parser.add_argument(
        "--common-dir",
        type=Path,
        default=Path.home() / "common",
        help="Directory containing components.cif and components.cif.rdkit_mol.pkl.",
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument(
        "--mode",
        choices=["all", "hotspots", "end_to_end"],
        default="all",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_ccd(args.common_dir)

    if args.mode in {"all", "hotspots"}:
        run_hotspot_benchmarks(args.warmup, args.repeat)
        print()
    if args.mode in {"all", "end_to_end"}:
        run_end_to_end_benchmark(args.sample_json, args.warmup, args.repeat)


if __name__ == "__main__":
    main()
