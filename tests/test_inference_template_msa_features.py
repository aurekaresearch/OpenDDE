"""Inference template and MSA feature construction.

These tests pin how inference builds the template and MSA inputs, and that it
agrees with the training side. The model only sees these features, so a change
here silently changes every prediction without raising an error.

For v2 (no template is the default, ``use_template=False``): training feeds 4
empty templates, ``template_aatype`` all 31 (gap), every atom/geometry feature
zero, ``template_token_mask`` all False. Inference must feed the same; the
template embedder runs on them even without templates. With templates disabled,
v1 expects one gap row followed by zero padding.

MSA: the inference assembly is the one training uses (``FeatureAssemblyLine``);
layout is paired rows first (the query only, without paired MSA), then the
unpaired rows of the chains side by side, padded with gaps. A single entity
repeats its query in the unpaired block; with several entities it stays in the
paired block only.
"""

import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from biotite.structure import AtomArray, BondList

from opendde.config.data import DATA_ROOT
from opendde.config.inference import build_inference_config
from opendde.data.constants import STD_RESIDUES, STD_RESIDUES_WITH_GAP
from opendde.data.inference import json_to_feature
from opendde.data.inference.featurizer import InferenceFeaturizer
from opendde.data.inference.json_to_feature import SampleDictToFeatures
from opendde.data.template.template_featurizer import InferenceTemplateFeaturizer
from opendde.data.utils import data_type_transform, make_dummy_feature
from opendde.model.modules.pairformer import _get_template_geometry_mask

_GAP = STD_RESIDUES_WITH_GAP["-"]
_NUM_TEMPLATES = 4
_THREE_LETTER = {
    "A": "ALA",
    "C": "CYS",
    "D": "ASP",
    "E": "GLU",
    "F": "PHE",
    "G": "GLY",
    "K": "LYS",
    "M": "MET",
    "N": "ASN",
    "V": "VAL",
    "W": "TRP",
    "Y": "TYR",
}
_NEEDS_CCD = pytest.mark.skipif(
    not os.path.exists(os.path.join(DATA_ROOT, "common/components.cif")),
    reason="CCD components.cif is unavailable",
)


def _ids(letters: str) -> list[int]:
    return [STD_RESIDUES[_THREE_LETTER[letter]] for letter in letters]


def _protein(chain_id: str, asym_id: int, letters: str) -> AtomArray:
    atom_names_per_res = ("N", "CA", "C", "O", "CB")
    element_by_name = {"N": "N", "O": "O", "S": "S"}
    res_names = [_THREE_LETTER[x] for x in letters]
    num_atom = len(res_names) * len(atom_names_per_res)
    atom_array = AtomArray(num_atom)

    atom_names, elements, res_ids, expanded_names = [], [], [], []
    centre_mask, ref_space_uid, tokatom_idx, res_perm, coords, bonds = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for res_idx, res_name in enumerate(res_names):
        offset = res_idx * len(atom_names_per_res)
        for local_idx, atom_name in enumerate(atom_names_per_res):
            atom_names.append(atom_name)
            elements.append(element_by_name.get(atom_name[0], "C"))
            res_ids.append(res_idx + 1)
            expanded_names.append(res_name)
            centre_mask.append(int(atom_name == "CA"))
            ref_space_uid.append(100 * asym_id + res_idx + 1)
            tokatom_idx.append(local_idx)
            res_perm.append(str(local_idx))
            coords.append(
                [10.0 * asym_id + res_idx, float(local_idx), float(res_idx + local_idx)]
            )
        bonds.extend(
            [
                (offset + 0, offset + 1, 1),
                (offset + 1, offset + 2, 1),
                (offset + 2, offset + 3, 1),
                (offset + 1, offset + 4, 1),
            ]
        )
        if res_idx > 0:
            bonds.append((offset - len(atom_names_per_res) + 2, offset, 1))

    atom_array.chain_id[:] = chain_id
    atom_array.res_id[:] = np.asarray(res_ids)
    atom_array.ins_code[:] = ""
    atom_array.res_name[:] = np.asarray(expanded_names)
    atom_array.atom_name[:] = np.asarray(atom_names)
    atom_array.element[:] = np.asarray(elements)
    atom_array.hetero[:] = False
    atom_array.coord[:] = np.asarray(coords, dtype=np.float32)
    atom_array.bonds = BondList(num_atom, np.asarray(bonds, dtype=np.uint32))

    ca_mask = np.asarray(centre_mask, dtype=np.int64)
    annotations = {
        "label_asym_id": np.full(num_atom, chain_id),
        "auth_asym_id": np.full(num_atom, chain_id),
        "label_entity_id": np.full(num_atom, f"source_{asym_id}"),
        "label_seq_id": np.asarray(res_ids),
        "copy_id": np.ones(num_atom, dtype=np.int64),
        "mol_type": np.full(num_atom, "protein"),
        "chain_mol_type": np.full(num_atom, "protein"),
        "is_protein": np.ones(num_atom, dtype=np.int64),
        "is_ligand": np.zeros(num_atom, dtype=np.int64),
        "is_dna": np.zeros(num_atom, dtype=np.int64),
        "is_rna": np.zeros(num_atom, dtype=np.int64),
        "is_resolved": np.ones(num_atom, dtype=bool),
        "centre_atom_mask": ca_mask,
        "distogram_rep_atom_mask": ca_mask.copy(),
        "plddt_m_rep_atom_mask": ca_mask.copy(),
        "pae_rep_atom_mask": ca_mask.copy(),
        "modified_res_mask": np.zeros(num_atom, dtype=np.int64),
        "cano_seq_resname": np.asarray(expanded_names),
        "tokatom_idx": np.asarray(tokatom_idx, dtype=np.int64),
        "asym_id_int": np.full(num_atom, asym_id, dtype=np.int64),
        "entity_id_int": np.full(num_atom, asym_id, dtype=np.int64),
        "sym_id_int": np.zeros(num_atom, dtype=np.int64),
        "mol_id": np.full(num_atom, asym_id, dtype=np.int64),
        "entity_mol_id": np.full(num_atom, asym_id, dtype=np.int64),
        "mol_atom_index": np.zeros(num_atom, dtype=np.int64),
        "ref_space_uid": np.asarray(ref_space_uid, dtype=np.int64),
        "ref_pos": np.asarray(coords, dtype=np.float32),
        "ref_mask": np.ones(num_atom, dtype=np.int64),
        "ref_charge": np.zeros(num_atom, dtype=np.int64),
        "res_perm": np.asarray(res_perm),
        "resolution": np.full(num_atom, 2.0),
    }
    for name, values in annotations.items():
        atom_array.set_annotation(name, values)
    return atom_array


def _chain_entry(letters: str, **fields):
    return {"proteinChain": {"sequence": letters, "count": 1, **fields}}


def _features(
    monkeypatch,
    atom_array,
    sequences,
    *,
    model_name=None,
    use_msa=True,
    use_template=False,
    online_template_featurizer=None,
    msa_pair_as_unpair=True,
):
    # The atom array comes from the test, so building it from the CCD is skipped.
    monkeypatch.setattr(json_to_feature, "add_entity_atom_array", lambda d: d)
    monkeypatch.setattr(
        SampleDictToFeatures, "get_atom_array", lambda _self: atom_array
    )
    job_featurizer = object.__new__(InferenceFeaturizer)
    job_featurizer.configs = build_inference_config(
        model_name=model_name, fill_required_with_null=True
    )
    job_featurizer.use_msa = use_msa
    job_featurizer.use_template = use_template
    job_featurizer.online_template_featurizer = online_template_featurizer
    job_featurizer.msa_pair_as_unpair = msa_pair_as_unpair
    job_featurizer.use_rna_msa = True
    data, _ = job_featurizer.featurize({"name": "x", "sequences": sequences})
    return data["input_feature_dict"]


# ---------------------------------------------------------------- template


def test_no_template_returns_no_features_for_the_dummy_path():
    # InferenceFeaturizer builds the training empty templates only from an empty
    # dict. Assembling "empty" templates instead pads template_aatype with 0
    # (not 31) and drops template_token_mask.
    features = InferenceTemplateFeaturizer.make_template_feature(
        bioassembly=[_chain_entry("AAA")],
        atom_array=_protein("A", 0, "AAA"),
        use_template=False,
        online_template_featurizer=None,
    )

    assert features == {}


def test_v1_disabled_templates_keep_one_gap_row_and_zero_padding(monkeypatch):
    features = _features(
        monkeypatch,
        _protein("A", 0, "ACDEFG"),
        [_chain_entry("ACDEFG")],
        model_name="opendde_v1",
        use_template=False,
    )
    aatype = features["template_aatype"]
    assert aatype.shape == (_NUM_TEMPLATES, 6)
    assert (aatype[0] == _GAP).all()
    assert not aatype[1:].any()


@pytest.mark.parametrize("use_template", [False, True])
def test_inference_without_template_feeds_the_training_empty_templates(
    monkeypatch, use_template
):
    # use_template=True without a template hit is the same input as no template.
    features = _features(
        monkeypatch,
        _protein("A", 0, "ACDEFG"),
        [_chain_entry("ACDEFG")],
        use_template=use_template,
    )

    num_token = 6
    assert features["template_aatype"].dtype == torch.long
    assert features["template_aatype"].shape == (_NUM_TEMPLATES, num_token)
    assert (features["template_aatype"] == _GAP).all()
    assert features["template_token_mask"].dtype == torch.bool
    assert features["template_token_mask"].shape == (_NUM_TEMPLATES, num_token)
    assert not features["template_token_mask"].any()
    assert features["template_visibility_id"].shape == (_NUM_TEMPLATES, num_token)
    for name in (
        "template_atom_mask",
        "template_atom_positions",
        "template_pseudo_beta_mask",
        "template_backbone_frame_mask",
        "template_distogram",
        "template_unit_vector",
    ):
        assert features[name].shape[0] == _NUM_TEMPLATES, name
        assert not features[name].any(), name


def test_inference_empty_templates_equal_the_training_dummy_templates(monkeypatch):
    features = _features(
        monkeypatch, _protein("A", 0, "ACDEFG"), [_chain_entry("ACDEFG")]
    )
    expected = data_type_transform(
        feat_or_label_dict=make_dummy_feature(
            {
                "token_index": features["token_index"],
                "atom_to_token_idx": features["atom_to_token_idx"],
                "msa": features["msa"],
            },
            dummy_feats=["template"],
        )
    )

    for name, value in expected.items():
        if name.startswith("template_"):
            torch.testing.assert_close(features[name], value, msg=name)


def test_empty_templates_expose_no_geometry_to_the_template_embedder(monkeypatch):
    # Why the empty templates are inert: with token_mask False no pair is visible.
    features = _features(
        monkeypatch, _protein("A", 0, "ACDEFG"), [_chain_entry("ACDEFG")]
    )

    for template_id in range(_NUM_TEMPLATES):
        mask = _get_template_geometry_mask(features, template_id, torch.float32)
        assert not mask.any(), template_id


@_NEEDS_CCD
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="template inputs with a real template still pad template_aatype with 0 "
    "and emit no template_token_mask/template_visibility_id; remove this marker "
    "when the real-template path is aligned with training",
)
def test_inference_with_a_template_pads_with_training_empty_templates(
    monkeypatch, tmp_path
):
    # Rows without a template must be the training empty template (gap, token
    # mask False) and the template row must be marked valid in template_token_mask.
    hit = {
        "template_aatype": np.arange(6, dtype=np.int32),
        "template_all_atom_masks": np.ones((6, 37)),
        "template_all_atom_positions": np.random.default_rng(0).normal(size=(6, 37, 3)),
        "template_domain_names": b"1abc_A",
        "template_release_date": b"2020-01-01",
        "template_sequence": b"ACDEFG",
    }
    template_hits = tmp_path / "hits.a3m"
    template_hits.write_text(">1abc_A\nACDEFG\n")
    online_template_featurizer = SimpleNamespace(
        get_templates=lambda **_kwargs: (SimpleNamespace(features=[hit]), None)
    )

    features = _features(
        monkeypatch,
        _protein("A", 0, "ACDEFG"),
        [_chain_entry("ACDEFG", templatesPath=str(template_hits))],
        use_template=True,
        online_template_featurizer=online_template_featurizer,
    )

    assert (features["template_aatype"][1:] == _GAP).all()
    token_mask = features["template_token_mask"]
    assert token_mask[0].all() and not token_mask[1:].any()
    assert features["template_visibility_id"].shape == (_NUM_TEMPLATES, 6)


# --------------------------------------------------------------------- MSA

_DELETION_A3M = ">q\nACDEFG\n>h1\nAaaCDEFA\n>h2\nA-DEFG\n>h3\nGCDEFA\n"


def test_no_msa_feeds_the_training_dummy_msa(monkeypatch):
    features = _features(
        monkeypatch,
        _protein("A", 0, "ACDEFG"),
        [_chain_entry("ACDEFG", unpairedMsa=_DELETION_A3M)],
        use_msa=False,
    )

    query = features["restype"].argmax(-1)
    assert features["msa"].tolist() == [query.tolist()]
    torch.testing.assert_close(features["profile"], features["restype"])
    for name in ("has_deletion", "deletion_value", "deletion_mean"):
        assert not features[name].any(), name
    num_alignments = [name for name in features if name.endswith("_num_alignments")]
    assert len(num_alignments) == 8
    assert all(int(features[name]) == 0 for name in num_alignments)


def test_msa_rows_are_paired_query_then_unpaired_rows(monkeypatch):
    features = _features(
        monkeypatch,
        _protein("A", 0, "ACDEFG"),
        [_chain_entry("ACDEFG", unpairedMsa=_DELETION_A3M)],
    )

    query = _ids("ACDEFG")
    expected = [
        query,  # paired block: a single entity has only its query
        query,  # unpaired block starts with the query
        _ids("ACDEFA"),  # h1, its insertion removed
        [*_ids("A"), _GAP, *_ids("DEFG")],  # h2, a gap in the second column
        _ids("GCDEFA"),
    ]
    assert features["msa"].tolist() == expected
    assert features["msa"].dtype == torch.long
    assert features["msa"][0].tolist() == features["restype"].argmax(-1).tolist()
    assert features["msa_mask"].dtype == torch.bool and features["msa_mask"].all()
    assert int(features["prot_paired_num_alignments"]) == 1
    assert int(features["prot_unpaired_num_alignments"]) == 4


def test_msa_deletions_and_profile(monkeypatch):
    features = _features(
        monkeypatch,
        _protein("A", 0, "ACDEFG"),
        [_chain_entry("ACDEFG", unpairedMsa=_DELETION_A3M)],
    )

    # h1 has two inserted residues before its second column (row 2 of the MSA).
    assert features["has_deletion"].nonzero().tolist() == [[2, 1]]
    assert features["deletion_value"][2, 1] == pytest.approx(
        math.atan(2 / 3) * 2 / math.pi
    )
    assert features["deletion_value"].nonzero().tolist() == [[2, 1]]
    # deletion_mean and profile are taken over the 4 unpaired rows.
    assert features["deletion_mean"].tolist() == pytest.approx([0, 0.5, 0, 0, 0, 0])
    assert features["profile"].shape == (6, len(STD_RESIDUES_WITH_GAP))
    torch.testing.assert_close(features["profile"].sum(-1), torch.ones(6))
    assert features["profile"][1, _ids("C")[0]] == pytest.approx(0.75)
    assert features["profile"][1, _GAP] == pytest.approx(0.25)
    assert features["profile"][0, _ids("A")[0]] == pytest.approx(0.75)
    assert features["profile"][0, _ids("G")[0]] == pytest.approx(0.25)


def test_unpaired_msa_rows_are_deduplicated_against_the_query_and_each_other(
    monkeypatch,
):
    features = _features(
        monkeypatch,
        _protein("A", 0, "ACDEFG"),
        [
            _chain_entry(
                "ACDEFG",
                unpairedMsa=">q\nACDEFG\n>d\nACDEFG\n>h1\nGCDEFA\n>h2\nGCDEFA\n",
            )
        ],
    )

    query = _ids("ACDEFG")
    assert features["msa"].tolist() == [query, query, _ids("GCDEFA")]
    assert int(features["prot_unpaired_num_alignments"]) == 2


def test_msa_of_two_entities_is_side_by_side_padded_with_gaps(monkeypatch):
    chain = _protein("A", 0, "ACDEFG") + _protein("B", 1, "WYVKMN")
    features = _features(
        monkeypatch,
        chain,
        [
            _chain_entry(
                "ACDEFG", unpairedMsa=">q\nACDEFG\n>a1\nACDEFA\n>a2\nGCDEFG\n"
            ),
            _chain_entry("WYVKMN", unpairedMsa=">q\nWYVKMN\n>b1\nWYVKMA\n"),
        ],
    )

    assert features["restype"].argmax(-1).tolist() == _ids("ACDEFGWYVKMN")
    assert features["msa"].tolist() == [
        _ids("ACDEFGWYVKMN"),  # paired block: both queries (not repeated below)
        _ids("ACDEFAWYVKMA"),  # a1 next to b1, not below it
        [*_ids("GCDEFG"), *[_GAP] * 6],  # chain B is one row shallower: gap padded
    ]
    assert int(features["prot_paired_num_alignments"]) == 1
    assert int(features["prot_unpaired_num_alignments"]) == 2


def test_paired_msa_of_a_single_entity_is_used_as_unpaired_only_on_request(
    monkeypatch,
):
    paired_only = _chain_entry("ACDEFG", pairedMsa=">q\nACDEFG\n>p1\nACDEFA\n")
    atom_array = _protein("A", 0, "ACDEFG")

    as_unpaired = _features(
        monkeypatch, atom_array, [paired_only], msa_pair_as_unpair=True
    )
    ignored = _features(
        monkeypatch, atom_array, [paired_only], msa_pair_as_unpair=False
    )

    query = _ids("ACDEFG")
    assert as_unpaired["msa"].tolist() == [query, query, _ids("ACDEFA")]
    assert ignored["msa"].tolist() == [query, query]


def test_msa_is_not_used_for_chains_of_up_to_four_residues(monkeypatch):
    features = _features(
        monkeypatch,
        _protein("A", 0, "ACDE"),
        [_chain_entry("ACDE", unpairedMsa=">q\nACDE\n>h\nGCDE\n")],
    )

    query = _ids("ACDE")
    assert features["msa"].tolist() == [query, query]


def test_real_msa_features_have_the_schema_of_the_dummy_msa(monkeypatch):
    # A change to one MSA path must show up in the other.
    atom_array = _protein("A", 0, "ACDEFG")
    sequences = [_chain_entry("ACDEFG", unpairedMsa=_DELETION_A3M)]
    real = _features(monkeypatch, atom_array, sequences)
    dummy = _features(monkeypatch, atom_array, sequences, use_msa=False)

    msa_keys = {
        "msa",
        "has_deletion",
        "deletion_value",
        "profile",
        "deletion_mean",
        *[name for name in dummy if name.endswith("_num_alignments")],
    }
    assert msa_keys <= real.keys()
    for name in msa_keys:
        assert real[name].ndim == dummy[name].ndim, name
        assert real[name].shape[1:] == dummy[name].shape[1:], name
    assert real["msa"].dtype == dummy["msa"].dtype == torch.long
