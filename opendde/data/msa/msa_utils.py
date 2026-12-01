# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
import re
import string
from collections.abc import Mapping, MutableMapping, Sequence
from typing import Any, List, Optional, Set, Tuple

import numpy as np

from opendde.data.constants import (
    DNA_CHAIN,
    LIGAND_CHAIN_TYPES,
    MSA_DNA_SEQ_TO_ID,
    MSA_PROTEIN_SEQ_TO_ID,
    MSA_RNA_SEQ_TO_ID,
    PROTEIN_CHAIN,
    RNA_CHAIN,
    STANDARD_POLYMER_CHAIN_TYPES,
    STD_RESIDUES_WITH_GAP,
)
from opendde.data.tools.common import parse_fasta
from opendde.utils.logger import get_logger

logger = get_logger(__name__)

# Type Aliases
FeatureDict = Mapping[str, Any]
MutableFeatureDict = MutableMapping[str, Any]

# Regex for species identification
_UNIPROT_REGEX = re.compile(
    r"(?:tr|sp)\|[A-Z0-9]{6,10}(?:_\d+)?\|(?:[A-Z0-9]{1,10}_)(?P<SpeciesId>[A-Z0-9]{1,5})"
)
_UNIREF_REGEX = re.compile(r"^UniRef100_[^_]+_([^_/]+)")
_OPENDDE_PAIRED_ROW_REGEX = re.compile(r"^OpenDDEPairedRow:(?P<RowId>\d+)(?:\s|$)")

MSA_GAP_IDX = STD_RESIDUES_WITH_GAP["-"]
NUM_SEQ_NUM_RES_MSA_FEATURES = ("msa", "msa_mask", "deletion_matrix")
MSA_PAD_VALUES: dict[str, int] = {
    "msa": MSA_GAP_IDX,
    "msa_mask": 1,
    "deletion_matrix": 0,
}


class MSACore:
    """Basic MSA parsing and numerical conversion operations."""

    @staticmethod
    def parse_fasta(fasta_str: str) -> Tuple[List[str], List[str]]:
        """
        Parses a FASTA/A3M format string into sequences and descriptions.

        Args:
            fasta_str: The input string in FASTA or A3M format.

        Returns:
            A tuple of (list of sequences, list of descriptions).
        """
        return parse_fasta(fasta_str)

    @staticmethod
    def sequences_to_array(
        sequences: Sequence[str],
        chain_type: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Converts sequence strings into numerical arrays and deletion matrices.

        Args:
            sequences: A list of aligned sequence strings.
            chain_type: Type of the chain (PROTEIN_CHAIN, DNA_CHAIN, RNA_CHAIN).

        Returns:
            A tuple of (msa_array, deletion_array).

        Raises:
            ValueError: If the chain type is unsupported.
        """
        char_maps = {
            PROTEIN_CHAIN: MSA_PROTEIN_SEQ_TO_ID,
            DNA_CHAIN: MSA_DNA_SEQ_TO_ID,
            RNA_CHAIN: MSA_RNA_SEQ_TO_ID,
        }
        if chain_type not in char_maps:
            raise ValueError(f"Unsupported chain type: {chain_type}")

        cmap = char_maps[chain_type]
        if not sequences:
            return np.zeros((0, 0), dtype=np.int32), np.zeros((0, 0), dtype=np.int32)

        # Build lookup table: ASCII ordinal -> encoded value (-1 for insertion chars)
        lut = np.full(128, -1, dtype=np.int32)
        for char, val in cmap.items():
            lut[ord(char)] = val

        rows, cols = len(sequences), sum(1 for c in sequences[0] if c in cmap)
        msa_arr = np.zeros((rows, cols), dtype=np.int32)
        del_arr = np.zeros((rows, cols), dtype=np.int32)

        # All rows are handled as one flat buffer. Insertion characters are sparse,
        # so deletion counts are derived from runs of insertion positions.
        lut8 = lut.astype(np.uint8)  # insertion chars (-1) -> 255
        lengths = np.fromiter(map(len, sequences), dtype=np.int64, count=rows)
        ends = np.cumsum(lengths)
        starts = ends - lengths
        mapped = lut8[np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)]
        aligned_mask = mapped != 255
        aligned_vals = mapped[aligned_mask]
        ins_pos = np.flatnonzero(~aligned_mask)
        ins_row = np.searchsorted(ends, ins_pos, side="right")
        n_ins = np.bincount(ins_row, minlength=rows)
        n_aligned = lengths - n_ins

        if (n_aligned == cols).all():
            msa_arr[:] = aligned_vals.reshape(rows, cols)
        else:
            a_row = np.repeat(np.arange(rows), n_aligned)
            a_col = np.arange(len(aligned_vals)) - np.repeat(
                np.cumsum(n_aligned) - n_aligned, n_aligned
            )
            keep = a_col < cols
            msa_arr[a_row[keep], a_col[keep]] = aligned_vals[keep]

        # One run of consecutive insertion chars (within a row) is the deletion count
        # of the next aligned position.
        run_start = np.flatnonzero(
            np.concatenate(([True], (np.diff(ins_pos) != 1) | (np.diff(ins_row) != 0)))
        )[: len(ins_pos)]
        run_len = np.diff(np.append(run_start, len(ins_pos)))
        run_row = ins_row[run_start]
        ins_before_row = np.cumsum(n_ins) - n_ins
        run_col = (
            ins_pos[run_start] - starts[run_row] - (run_start - ins_before_row[run_row])
        )
        keep = (run_col < n_aligned[run_row]) & (run_col < cols)
        del_arr[run_row[keep], run_col[keep]] = run_len[keep]
        return msa_arr, del_arr


class RawMsa:
    """
    Represents a single MSA and handles deduplication and featurization logic.

    Args:
        query: The query sequence string.
        chain_type: Type of the chain.
        sequences: List of sequence strings in the alignment.
        descriptions: List of description strings for the sequences.
        deduplicate: Whether to deduplicate sequences.
    """

    def __init__(
        self,
        query: str,
        chain_type: str,
        sequences: Sequence[str],
        descriptions: Sequence[str],
        deduplicate: bool = True,
    ) -> None:
        self.query = query
        self.chain_type = chain_type
        if deduplicate:
            self.seqs, self.descs = self._deduplicate_sequences(sequences, descriptions)
        else:
            self.seqs, self.descs = list(sequences), list(descriptions)

        # Make sure the MSA always has at least the query.
        self.seqs = self.seqs or [query]
        self.descs = self.descs or ["Original query"]

        if not self._verify_query():
            raise ValueError(
                f"MSA query/size mismatch for {chain_type}, falling back to query only."
            )

    def _verify_query(self) -> bool:
        """Ensures the first sequence in the MSA is equivalent to the query sequence."""
        if self.chain_type not in STANDARD_POLYMER_CHAIN_TYPES:
            return self.seqs[0] == self.query
        q_arr, _ = MSACore.sequences_to_array([self.query], self.chain_type)
        m_arr, _ = MSACore.sequences_to_array([self.seqs[0]], self.chain_type)
        # Only check the shape in case the query (the first sequence in the MSA)
        # is not explicitly included in the A3M file provided by the user.
        return np.array_equal(q_arr.shape, m_arr.shape)

    @staticmethod
    def _deduplicate_sequences(
        seqs: Sequence[str], descs: Sequence[str]
    ) -> Tuple[List[str], List[str]]:
        """Removes duplicate sequences, ignoring insertions (lowercase characters)."""
        u_seqs, u_descs, seen = [], [], set()
        table = str.maketrans("", "", string.ascii_lowercase)
        for s, d in zip(seqs, descs):
            stripped = s.translate(table)
            if stripped not in seen:
                seen.add(stripped)
                u_seqs.append(s)
                u_descs.append(d)
        return u_seqs, u_descs

    @classmethod
    def from_a3m(
        cls,
        query: str,
        ctype: str,
        a3m: str,
        depth_limit: Optional[int] = None,
        dedup: bool = True,
    ) -> "RawMsa":
        """
        Constructs a RawMsa instance from A3M content.

        Args:
            query: The query sequence.
            ctype: The chain type.
            a3m: The A3M format string.
            depth_limit: Optional maximum number of sequences to keep.
            dedup: Whether to deduplicate sequences.

        Returns:
            An instance of RawMsa.
        """
        s, d = MSACore.parse_fasta(a3m)
        if depth_limit and 0 < depth_limit < len(s):
            s, d = s[:depth_limit], d[:depth_limit]
        return cls(query, ctype, s, d, dedup)

    @classmethod
    def merge(cls, msas: Sequence["RawMsa"], deduplicate: bool = True) -> "RawMsa":
        """
        Merges multiple RawMsa objects into one.

        Args:
            msas: A sequence of RawMsa objects.
            deduplicate: Whether to deduplicate the resulting merged MSA.

        Returns:
            A new RawMsa object representing the merged alignment.

        Raises:
            ValueError: If no MSAs are provided.
        """
        if not msas:
            raise ValueError("No MSAs provided for merging.")
        return cls(
            msas[0].query,
            msas[0].chain_type,
            [s for m in msas for s in m.seqs],
            [d for m in msas for d in m.descs],
            deduplicate,
        )

    @property
    def depth(self) -> int:
        """Returns the number of sequences in the MSA."""
        return len(self.seqs)

    def featurize(self) -> MutableFeatureDict:
        """
        Extracts numerical features from the MSA.

        Returns:
            A mutable dictionary of MSA features.
        """
        msa_arr, del_arr = MSACore.sequences_to_array(self.seqs, self.chain_type)
        return {
            "msa": msa_arr,
            "deletion_matrix": del_arr,
            "msa_species_identifiers": np.array(
                MSAPairingEngine.get_species_ids(self.descs), dtype=object
            ),
            "num_alignments": np.array(len(self.seqs), dtype=np.int32),
        }

    def to_a3m(self) -> str:
        """Serializes the MSA back into A3M string format."""
        return "\n".join([f">{d}\n{s}" for d, s in zip(self.descs, self.seqs)]) + "\n"


class MSAPairingEngine:
    """Manages MSA pairing by species and post-pairing processing."""

    @staticmethod
    def get_species_ids(descriptions: Sequence[str]) -> List[str]:
        """Extracts species identifiers from UniProt or UniRef description lines."""
        ids = []
        for d in descriptions:
            d = d.strip()
            paired_row = _OPENDDE_PAIRED_ROW_REGEX.match(d)
            if paired_row:
                ids.append(f"opendde-paired-row:{paired_row.group('RowId')}")
                continue

            m = _UNIPROT_REGEX.match(d) or _UNIREF_REGEX.match(d)
            if m:
                ids.append(
                    m.group("SpeciesId") if "SpeciesId" in m.groupdict() else m.group(1)
                )
            else:
                ids.append("")
        return ids

    @staticmethod
    def _align_species(
        all_species: Sequence[str],
        chain_species_map: Sequence[Mapping[str, np.ndarray]],
        species_min_hits: Mapping[str, int],
    ) -> np.ndarray:
        """Aligns MSA row indices based on species."""
        species_blocks = []
        for species in all_species:
            chain_row_indices = []
            for species_to_rows in chain_species_map:
                min_msa_size = species_min_hits[species]
                if species not in species_to_rows:
                    row_indices = np.full(min_msa_size, fill_value=-1, dtype=np.int32)
                else:
                    row_indices = species_to_rows[species][:min_msa_size]
                chain_row_indices.append(row_indices)
            species_block = np.stack(chain_row_indices, axis=1)
            species_blocks.append(species_block)
        return np.concatenate(species_blocks, axis=0)

    @staticmethod
    def pair_chains_by_species(
        chains: Sequence[MutableFeatureDict],
        max_paired: int,
        active_chains: Set[str],
        max_per_species: int,
    ) -> List[MutableFeatureDict]:
        """
        Aligns MSA rows across different chains based on species identifiers.

        Args:
            chains: List of chain feature dictionaries.
            max_paired: Maximum number of paired rows.
            active_chains: Set of chain IDs that should be paired.
            max_per_species: Maximum number of rows allowed per species.

        Returns:
            A list of feature dictionaries with paired MSA information.
        """
        chain_species_map = []
        all_species_counts = {}
        species_min_hits = {}

        for c in chains:
            ids = c.get("msa_species_identifiers_all_seq", np.array([]))
            if (
                ids.size == 0
                or (ids.size == 1 and not ids[0])
                or c["chain_id"] not in active_chains
            ):
                chain_species_map.append({})
                continue

            row_indices = np.arange(len(ids))
            sort_idxs = ids.argsort()
            ids = ids[sort_idxs]
            row_indices = row_indices[sort_idxs]

            species, unique_row_indices = np.unique(ids, return_index=True)
            grouped_row_indices = np.split(row_indices, unique_row_indices[1:])
            mapping = dict(zip(species, grouped_row_indices))
            chain_species_map.append(mapping)

            for s in species:
                all_species_counts[s] = all_species_counts.get(s, 0) + 1

            for s, idxs in mapping.items():
                species_min_hits[s] = min(
                    species_min_hits.get(s, max_per_species), len(idxs)
                )

        ranked_species = {}
        for s, count in all_species_counts.items():
            if not s or count <= 1:
                continue
            ranked_species.setdefault(count, []).append(s)

        pair_idxs = [np.zeros((1, len(chains)), dtype=np.int32)]  # Always keep Query
        current_total = 0
        for count in sorted(ranked_species.keys(), reverse=True):
            all_species = ranked_species[count]
            rows = MSAPairingEngine._align_species(
                all_species, chain_species_map, species_min_hits
            )
            rank = np.sum(np.log(np.abs(rows.astype(np.float32)) + 1e-10), axis=1)
            pair_idxs.append(rows[np.argsort(rank)])
            current_total += rows.shape[0]
            if current_total >= max_paired:
                break

        final_idxs = np.concatenate(pair_idxs, axis=0)[:max_paired]

        new_chains = []
        for i, c in enumerate(chains):
            nc = {k: v for k, v in c.items() if "all_seq" not in k}
            sel = final_idxs[:, i]
            for f in ["msa", "deletion_matrix"]:
                src = c[f"{f}_all_seq"]
                padded = np.concatenate(
                    [src, np.full((1, src.shape[1]), MSA_PAD_VALUES[f], src.dtype)],
                    axis=0,
                )
                nc[f"{f}_all_seq"] = padded[sel]
            nc["num_alignments_all_seq"] = np.array(nc["msa_all_seq"].shape[0])
            new_chains.append(nc)
        return new_chains

    @staticmethod
    def cleanup_unpaired_features(
        chains: List[MutableFeatureDict],
    ) -> List[MutableFeatureDict]:
        """Removes sequences from unpaired MSA that are already present in paired MSA."""
        for c in chains:
            paired_bytes = {row.tobytes() for row in c["msa_all_seq"].astype(np.int8)}
            keep = [
                i
                for i, row in enumerate(c["msa"].astype(np.int8))
                if row.tobytes() not in paired_bytes
            ]
            for k in ["msa", "deletion_matrix", "msa_species_identifiers"]:
                c[k] = c[k][keep]
            c["num_alignments"] = np.array(c["msa"].shape[0], dtype=np.int32)
        return chains

    @staticmethod
    def filter_all_gapped_rows(
        chains: List[MutableFeatureDict], active_asyms: Sequence[int]
    ) -> List[MutableFeatureDict]:
        """Removes rows from the paired MSA that consist entirely of gaps."""
        subset = [c["msa_all_seq"] for c in chains if c["asym_id"][0] in active_asyms]
        if not subset:
            return chains
        non_gap_mask = np.any(np.concatenate(subset, axis=1) != MSA_GAP_IDX, axis=1)
        for c in chains:
            for k in ["msa_all_seq", "deletion_matrix_all_seq"]:
                if k in c:
                    c[k] = c[k][non_gap_mask]
            c["num_alignments_all_seq"] = np.array(np.sum(non_gap_mask))
        return chains

    @staticmethod
    def merge_chain_features(chains: Sequence[FeatureDict], key: str) -> np.ndarray:
        """Merges MSA features across different chains, padding unpaired sequences where necessary."""
        if "_all_seq" in key:
            return np.concatenate([c[key] for c in chains], axis=1)
        max_d = max(c[key].shape[0] for c in chains)
        pads = [
            np.pad(
                c[key],
                ((0, max_d - c[key].shape[0]), (0, 0)),
                constant_values=MSA_PAD_VALUES.get(key, 0),
            )
            for c in chains
        ]
        return np.concatenate(pads, axis=1)


def map_to_standard(
    asym_ids: np.ndarray, res_ids: np.ndarray, meta: Mapping[int, Mapping[str, Any]]
) -> np.ndarray:
    """
    Maps residue indices to a standardized MSA coordinate system.

    Args:
        asym_ids: Array of asymmetric IDs.
        res_ids: Array of residue IDs.
        meta: Metadata dictionary containing chain info and sequences.

    Returns:
        Array of standardized indices.
    """
    uids = [f"{a}-{b}" for a, b in zip(asym_ids, res_ids)]
    std_uids = []
    for aid, info in meta.items():
        std_uids.extend([f"{aid}-{x}" for x in range(1, len(info["sequence"]) + 1)])

    lookup = {uid: i for i, uid in enumerate(std_uids)}
    result = []
    for u in uids:
        idx = lookup.get(u)
        if idx is None:
            # Fallback: map to the first residue of the same chain
            asym_id = u.split("-")[0]
            idx = lookup.get(f"{asym_id}-1", -1)
        result.append(idx)

    result = np.array(result, dtype=np.int32)

    bad_mask = result < 0
    if bad_mask.any():
        bad_uids = [u for u, m in zip(uids, bad_mask) if m]
        known_asyms = sorted({uid.split("-")[0] for uid in std_uids})
        raise ValueError(
            "map_to_standard could not map residues to the standardized coordinate "
            f"system (unmapped ids: {bad_uids[:5]}, known asym_ids: {known_asyms})."
        )

    return result


def get_safe_entity_id_for_template_copy(
    bioassembly: Mapping[int, Mapping[str, Any]],
) -> List[str]:
    """Identifies entity IDs that have consistent sequences across all chains."""
    eid_to_seqs = {}
    for aid, info in bioassembly.items():
        eid = info["entity_id"]
        seq = info["sequence"]
        eid_to_seqs.setdefault(eid, set()).add(seq)
    return [eid for eid, seqs in eid_to_seqs.items() if len(seqs) == 1]


def ensure_ends_with_newline(s: Optional[str]) -> Optional[str]:
    """
    Ensure the given string ends with a newline character.

    If the string is non-empty and does not already end with '\\n',
    append '\\n'. Empty strings are returned unchanged.

    Args:
        s (str): Input string.

    Returns:
        str: The input string guaranteed to end with '\\n' when non-empty.
    """
    if not s:
        return s
    if not s.endswith("\n"):
        s += "\n"
    return s


def polymer_chain_type(entity_poly_type: dict[str, str], entity_id: str) -> str:
    return {
        "polypeptide(L)": PROTEIN_CHAIN,
        "polyribonucleotide": RNA_CHAIN,
        "polydeoxyribonucleotide": DNA_CHAIN,
    }.get(entity_poly_type.get(entity_id, "non-polymer"), LIGAND_CHAIN_TYPES)


def select_asset(
    *,
    chain_id: str,
    entity_id: str,
    sequence: str,
    by_chain_id: dict[str, dict[str, Any]],
    by_entity_id: dict[str, list[dict[str, Any]]],
) -> Optional[dict[str, Any]]:
    if chain_id in by_chain_id:
        return by_chain_id[chain_id]

    entity_assets = by_entity_id.get(entity_id, [])
    if len(entity_assets) == 1:
        return entity_assets[0]

    sequence_matches = [
        asset for asset in entity_assets if asset.get("sequence") == sequence
    ]
    if len(sequence_matches) == 1:
        return sequence_matches[0]
    return None
