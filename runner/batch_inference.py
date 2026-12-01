# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Union

import click
from Bio import SeqIO

from opendde.config.inference import build_inference_config, validate_inference_schedule
from opendde.config.model_registry import DEFAULT_MODEL_NAME, model_configs
from opendde.config.schema import (
    INFERENCE_DEVICE_CHOICES,
    INFERENCE_DTYPE_CHOICES,
    OpenDDEConfig,
)
from opendde.data.inference.input_validation import validate_inference_seed
from opendde.data.inference.json_maker import cif_to_input_json
from opendde.data.tools import kalign
from opendde.data.utils import pdb_to_cif
from opendde.tfg.config import parse_rigid_overrides
from opendde.utils.distributed import DIST_WRAPPER
from opendde.utils.logger import get_logger
from opendde.utils.logging_config import init_logging
from runner.cli import CONTEXT_SETTINGS, opendde_cli
from runner.inference import (
    InferenceRunner,
    load_inference_jobs,
    opendde_kernel_inference_context,
)
from runner.msa_search import msa_search, update_infer_json
from runner.rna_msa_search import update_rna_msa_info
from runner.template_search import update_template_info

logger = get_logger(__name__)
SUPPORTED_MODELS = tuple(model_configs.keys())
_GENERATED_INPUT_SUFFIXES = ("-update-msa.json", "-final-updated.json")

# Search tools and databases of the template and RNA MSA searches, as
# ``preprocess_input`` keyword -> option help.
TEMPLATE_SEARCH_TOOLS = {
    "hmmsearch_binary_path": "Path to hmmsearch (searches in PATH if not provided).",
    "hmmbuild_binary_path": "Path to hmmbuild (searches in PATH if not provided).",
    "seqres_database_path": "Path to the sequence database for template search.",
}
RNA_MSA_SEARCH_TOOLS = {
    "nhmmer_binary_path": "Path to nhmmer for RNA MSA search.",
    "hmmalign_binary_path": "Path to hmmalign for RNA MSA search.",
    "hmmbuild_rna_binary_path": "Path to RNA-specific hmmbuild.",
    "ntrna_database_path": "Path to the NT-RNA database.",
    "rfam_database_path": "Path to the Rfam database.",
    "rna_central_database_path": "Path to the RNAcentral database.",
    "nhmmer_n_cpu": "Number of CPUs for nhmmer.",
}


def search_tool_options(*tool_tables: dict[str, str]):
    """Click options for the search tools of ``tool_tables``."""

    def decorate(command):
        for table in reversed(tool_tables):
            for name, help_text in reversed(table.items()):
                command = click.option(
                    f"--{name}",
                    type=int if name == "nhmmer_n_cpu" else str,
                    default=None,
                    help=help_text,
                )(command)
        return command

    return decorate


def _discover_inference_jsons(json_file: str, out_dir: str) -> list[str]:
    """Return stable source JSON paths while excluding generated output JSONs."""

    input_path = Path(json_file)
    if input_path.is_file():
        if input_path.suffix != ".json":
            raise RuntimeError(f"Inference input file must end with .json: {json_file}")
        return [str(input_path)]
    if not input_path.is_dir():
        raise RuntimeError(f"Can not read input file or directory: {json_file}")

    output_root = Path(out_dir).resolve()
    infer_jsons = []
    for path in input_path.rglob("*.json"):
        if not path.is_file() or path.name.endswith(_GENERATED_INPUT_SUFFIXES):
            continue
        resolved = path.resolve()
        if resolved == output_root or output_root in resolved.parents:
            continue
        infer_jsons.append(str(path))
    infer_jsons.sort()
    if not infer_jsons:
        raise RuntimeError(f"Can not read a valid source JSON file in {json_file}")
    return infer_jsons


def _load_input_collection(paths: list[str]) -> list[dict[str, Any]]:
    """The jobs of all files, rejecting names that would collide across files."""
    owners: dict[str, str] = {}
    jobs = []
    for path in paths:
        for job in load_inference_jobs(path):
            previous = owners.get(job["name"])
            if previous is not None:
                raise ValueError(
                    f"Inference job name {job['name']!r} occurs in both {previous} "
                    f"and {path}; the outputs would collide."
                )
            owners[job["name"]] = path
            jobs.append(job)
    return jobs


def preprocess_input(
    input_json: str,
    out_dir: str,
    use_msa: bool = True,
    use_template: bool = False,
    use_rna_msa: bool = False,
    hmmsearch_binary_path: Optional[str] = None,
    hmmbuild_binary_path: Optional[str] = None,
    seqres_database_path: Optional[str] = None,
    nhmmer_binary_path: Optional[str] = None,
    hmmalign_binary_path: Optional[str] = None,
    hmmbuild_rna_binary_path: Optional[str] = None,
    ntrna_database_path: Optional[str] = None,
    rfam_database_path: Optional[str] = None,
    rna_central_database_path: Optional[str] = None,
    nhmmer_n_cpu: Optional[int] = None,
) -> str:
    """
    Preprocess the input JSON file by performing MSA, template, and RNA MSA searches as needed.

    Args:
        input_json (str): Path to the input JSON file.
        out_dir (str): Directory to save search results.
        use_msa (bool): Whether to use protein MSA.
        use_template (bool): Whether to use templates.
        use_rna_msa (bool): Whether to use RNA MSA.
        hmmsearch_binary_path (Optional[str]): Path to hmmsearch binary.
        hmmbuild_binary_path (Optional[str]): Path to hmmbuild binary.
        seqres_database_path (Optional[str]): Path to sequence database.
        nhmmer_binary_path (Optional[str]): Path to nhmmer binary.
        hmmalign_binary_path (Optional[str]): Path to hmmalign binary.
        hmmbuild_rna_binary_path (Optional[str]): Path to RNA hmmbuild binary.
        ntrna_database_path (Optional[str]): NT-RNA database path.
        rfam_database_path (Optional[str]): Rfam database path.
        rna_central_database_path (Optional[str]): RNAcentral database path.
        nhmmer_n_cpu (Optional[int]): Number of CPUs for nhmmer.

    Returns:
        str: Path to the updated JSON file.
    """
    generated_json_dir = os.path.join(
        os.path.abspath(out_dir),
        ".opendde_preprocessed",
        hashlib.blake2b(
            os.path.abspath(input_json).encode("utf-8"), digest_size=8
        ).hexdigest(),
    )

    # 1. Protein MSA search. When MSA is disabled, do not convert legacy MSA
    # metadata or write a derived JSON next to a potentially read-only input.
    if use_msa:
        msa_updated_json, _ = update_infer_json(
            input_json,
            out_dir,
            use_msa=True,
            json_output_dir=generated_json_dir,
        )
    else:
        msa_updated_json = input_json

    # Read the data (either original or updated)
    with open(msa_updated_json, "r") as f:
        json_data = json.load(f)

    actual_updated = False

    # 2. Template search
    if use_template:
        template_updated = update_template_info(
            json_data,
            hmmsearch_binary_path=hmmsearch_binary_path,
            hmmbuild_binary_path=hmmbuild_binary_path,
            seqres_database_path=seqres_database_path,
        )
        actual_updated = actual_updated or template_updated

    # 3. RNA MSA search
    if use_rna_msa:
        rna_updated = update_rna_msa_info(
            json_data,
            out_dir=out_dir,
            nhmmer_binary_path=nhmmer_binary_path,
            hmmalign_binary_path=hmmalign_binary_path,
            hmmbuild_binary_path=hmmbuild_rna_binary_path or hmmbuild_binary_path,
            ntrna_database_path=ntrna_database_path,
            rfam_database_path=rfam_database_path,
            rna_central_database_path=rna_central_database_path,
            nhmmer_n_cpu=nhmmer_n_cpu,
        )
        actual_updated = actual_updated or rna_updated

    if actual_updated:
        base, ext = os.path.splitext(os.path.basename(msa_updated_json))
        if "-update-msa" in base:
            output_json_name = base.replace("-update-msa", "-final-updated") + ext
        else:
            output_json_name = f"{base}-final-updated{ext}"

        os.makedirs(generated_json_dir, exist_ok=True)
        output_json = os.path.join(generated_json_dir, output_json_name)

        with open(output_json, "w") as f:
            json.dump(json_data, f, indent=4)
        logger.info(f"Input preprocessing completed, results saved to {output_json}")
        return output_json
    else:
        return msa_updated_json


def build_predict_config(
    out_dir: str = "./output",
    seeds: Optional[str] = None,
    cycle: int = 10,
    step: int = 200,
    sample: int = 5,
    dtype: str = "bf16",
    device: str = "auto",
    model_name: str = DEFAULT_MODEL_NAME,
    load_checkpoint_path: str = "",
    use_msa: bool = True,
    trimul_kernel: str = "auto",
    triatt_kernel: str = "auto",
    enable_cache: bool = True,
    enable_fusion: bool = True,
    enable_tf32: bool = True,
    deterministic: bool = False,
    use_template: bool = False,
    use_rna_msa: bool = False,
    need_atom_confidence: bool = True,
    kalign_binary_path: Optional[str] = None,
    use_tfg_guidance: bool = False,
    tfg_rigid: tuple[str, ...] = (),
) -> OpenDDEConfig:
    """The inference config of the ``pred`` options (see ``predict``)."""
    if use_rna_msa and not use_msa:
        raise ValueError(
            "--use_rna_msa true requires --use_msa true; the global MSA switch "
            "otherwise disables RNA MSA feature construction."
        )
    configs = build_inference_config(
        model_name=model_name, fill_required_with_null=True
    )
    if seeds:
        configs.seeds = [
            validate_inference_seed(seed.strip(), location="--seeds")
            for seed in seeds.split(",")
        ]
    configs.dump_dir = out_dir
    configs.load_checkpoint_path = load_checkpoint_path
    configs.model.N_cycle = cycle
    configs.sample_diffusion.N_step = step
    configs.sample_diffusion.N_sample = sample
    configs.dtype = dtype
    configs.device = device
    configs.use_msa = use_msa
    configs.triangle_multiplicative = trimul_kernel
    configs.triangle_attention = triatt_kernel
    configs.enable_diffusion_shared_vars_cache = enable_cache
    configs.enable_efficient_fusion = enable_fusion
    configs.enable_tf32 = enable_tf32
    configs.deterministic = deterministic
    configs.use_template = use_template
    configs.use_rna_msa = use_rna_msa
    configs.need_atom_confidence = need_atom_confidence
    configs.sample_diffusion.guidance["enable"] = use_tfg_guidance
    configs.sample_diffusion.guidance["rigid"].update(parse_rigid_overrides(tfg_rigid))
    # Revalidate the assigned values.
    configs = OpenDDEConfig.model_validate(configs.model_dump())
    validate_inference_schedule(configs)
    if kalign_binary_path is not None or use_template:
        configs.data.template.kalign_binary_path = kalign.resolve_kalign_binary(
            kalign_binary_path
        )
    return configs


def inference_jsons(
    json_file: str, configs: OpenDDEConfig, **search_tools: Any
) -> None:
    """Prepare and predict every job of a JSON file or a directory of JSON files.

    Under torchrun every rank takes its share of the jobs, runs their MSA,
    template and RNA MSA searches and predicts them.
    """
    with opendde_kernel_inference_context(configs):
        out_dir = configs.dump_dir
        jobs = _load_input_collection(_discover_inference_jsons(json_file, out_dir))
        jobs = jobs[DIST_WRAPPER.rank :: DIST_WRAPPER.world_size]
        logger.info(f"Rank {DIST_WRAPPER.rank} will infer {len(jobs)} jobs")
        if not jobs:
            return
        jobs_json = os.path.join(
            os.path.abspath(out_dir),
            ".opendde_preprocessed",
            f"jobs_rank{DIST_WRAPPER.rank}.json",
        )
        os.makedirs(os.path.dirname(jobs_json), exist_ok=True)
        with open(jobs_json, "w", encoding="utf-8") as handle:
            json.dump(jobs, handle, indent=4)
        configs.input_json_path = preprocess_input(
            jobs_json,
            out_dir=out_dir,
            use_msa=configs.use_msa,
            use_template=configs.use_template,
            use_rna_msa=configs.use_rna_msa,
            **search_tools,
        )
        InferenceRunner(configs).run_jobs(load_inference_jobs(configs.input_json_path))


@click.command(context_settings=CONTEXT_SETTINGS)
@click.option(
    "-i", "--input", type=str, required=True, help="Input JSON file or directory."
)
@click.option("-o", "--out_dir", default="./output", type=str, help="Output directory.")
@click.option(
    "-s",
    "--seeds",
    type=str,
    default=None,
    help="Seeds (comma-separated). Overrides JSON modelSeeds. "
    "If unset, uses modelSeeds from the input JSON, or a random seed when absent.",
)
@click.option("-c", "--cycle", type=int, default=10, help="Pairformer cycle number.")
@click.option("-p", "--step", type=int, default=200, help="Diffusion steps.")
@click.option("-e", "--sample", type=int, default=5, help="Number of samples.")
@click.option(
    "-d",
    "--dtype",
    type=click.Choice(INFERENCE_DTYPE_CHOICES, case_sensitive=False),
    default="bf16",
    help="Inference dtype. Defaults to bf16; pass fp32 for full precision.",
)
@click.option(
    "--device",
    type=click.Choice(INFERENCE_DEVICE_CHOICES, case_sensitive=False),
    default="auto",
    show_default=True,
    help="Inference device. Auto uses CUDA when available, then Apple MPS, otherwise CPU.",
)
@click.option(
    "-n",
    "--model_name",
    type=click.Choice(SUPPORTED_MODELS),
    default=DEFAULT_MODEL_NAME,
    help="Model name.",
)
@click.option(
    "--load_checkpoint_path",
    type=str,
    default="",
    help="Model checkpoint path. If unset, uses the released checkpoint of "
    "model_name under $OPENDDE_ROOT_DIR/checkpoint/.",
)
@click.option(
    "--use_msa",
    type=bool,
    default=True,
    help="Whether to use MSA for inference.",
)
@click.option(
    "--trimul_kernel",
    type=click.Choice(("auto", "cuequivariance", "torch"), case_sensitive=False),
    default="auto",
    help="Triangle multiplicative update kernel ('auto', 'cuequivariance', or 'torch').",
)
@click.option(
    "--triatt_kernel",
    type=click.Choice(("auto", "cuequivariance", "torch"), case_sensitive=False),
    default="auto",
    help="Triangle attention kernel ('auto', 'cuequivariance', or 'torch').",
)
@click.option(
    "--enable_cache",
    type=bool,
    default=True,
    help="Cache shareable variables in the diffusion module.",
)
@click.option(
    "--enable_fusion",
    type=bool,
    default=True,
    help="Enable efficient kernel fusion in the diffusion transformer.",
)
@click.option(
    "--enable_tf32",
    type=bool,
    default=True,
    help="Enable TF32 for FP32 matrix multiplications.",
)
@click.option(
    "--deterministic",
    type=bool,
    default=False,
    help="Enable deterministic PyTorch algorithms for reproducible inference.",
)
@click.option(
    "--use_template",
    type=bool,
    default=False,
    help="Use templates; searched for when the input JSON gives none.",
)
@click.option(
    "--use_rna_msa",
    type=bool,
    default=False,
    help="Use RNA MSA; searched for when the input JSON gives none.",
)
@click.option(
    "--need_atom_confidence",
    type=bool,
    default=True,
    help="Whether to compute atom-level confidence scores.",
)
@click.option(
    "--kalign_binary_path",
    type=str,
    default=None,
    help="Path to kalign (searches in PATH if not provided).",
)
@click.option(
    "--use_tfg_guidance",
    type=bool,
    default=False,
    help="Use Training-Free Guidance (TFG) for inference.",
)
@click.option(
    "--tfg_rigid",
    multiple=True,
    metavar="KEY=VALUE",
    help="Rigid-body guidance setting (sample_diffusion.guidance.rigid), e.g. "
    "contact=off or late_start=150; repeatable. See docs/tfg_constraint_guidance.md.",
)
@search_tool_options(TEMPLATE_SEARCH_TOOLS, RNA_MSA_SEARCH_TOOLS)
def predict(input: str, **options: Any) -> None:
    """Run OpenDDE structure prediction on a JSON file or a directory of JSON
    files, searching for the MSAs, templates and RNA MSAs the inputs lack."""
    init_logging()
    search_tools = {
        name: options.pop(name)
        for name in {**TEMPLATE_SEARCH_TOOLS, **RNA_MSA_SEARCH_TOOLS}
    }
    configs = build_predict_config(**options)
    logger.info(
        f"Run inference with input={input}, out_dir={configs.dump_dir}, model "
        f"{configs.model_name}: cycle={configs.model.N_cycle}, "
        f"step={configs.sample_diffusion.N_step}, "
        f"sample={configs.sample_diffusion.N_sample}, dtype={configs.dtype}, "
        f"use_msa={configs.use_msa}, use_template={configs.use_template}, "
        f"use_rna_msa={configs.use_rna_msa}, "
        f"tfg_guidance={configs.sample_diffusion.guidance['enable']}"
    )
    inference_jsons(input, configs, **search_tools)


@click.command(context_settings=CONTEXT_SETTINGS)
@click.option(
    "-i",
    "--input",
    type=str,
    required=True,
    help="PDB/CIF files or directory to generate inference JSONs.",
)
@click.option("-o", "--out_dir", type=str, default="./output", help="Output directory.")
@click.option(
    "--altloc",
    default="first",
    type=str,
    help=(
        "Select the first altloc conformation of each residue, "
        "or specify the altloc letter ('A', 'B', etc.)."
    ),
)
@click.option(
    "--assembly_id",
    default=None,
    type=str,
    help="Assembly ID for structure extension (default: no extension).",
)
@click.option(
    "--include_discont_poly_poly_bonds",
    default=False,
    is_flag=True,
    help="Whether to include discontinuous polymer-polymer bonds.",
)
def tojson(
    input: str,
    out_dir: str = "./output",
    altloc: str = "first",
    assembly_id: Optional[str] = None,
    include_discont_poly_poly_bonds: bool = False,
) -> List[str]:
    """
    Convert PDB or CIF files to JSON files for OpenDDE inference.

    Args:
        input (str): Input PDB/CIF file or directory.
        out_dir (str): Output directory for JSON files.
        altloc (str): Alternate location conformation selection.
        assembly_id (Optional[str]): Assembly ID for structure extension.
        include_discont_poly_poly_bonds (bool): Whether to include discontinuous polymer-polymer bonds.

    Returns:
        List[str]: List of generated JSON file paths.
    """
    init_logging()
    logger.info(
        f"Run tojson with input={input}, out_dir={out_dir}, "
        f"altloc={altloc}, assembly_id={assembly_id}"
        f", include_discont_poly_poly_bonds={include_discont_poly_poly_bonds}"
    )
    input_files = []
    if not os.path.exists(input):
        raise RuntimeError(f"input file {input} not exists.")
    if os.path.isdir(input):
        input_files.extend(
            [str(file) for file in Path(input).rglob("*") if file.is_file()]
        )
    elif os.path.isfile(input):
        input_files.append(input)
    else:
        raise RuntimeError(f"can not read a special file: {input}")

    input_files = [
        file for file in input_files if file.endswith(".pdb") or file.endswith(".cif")
    ]
    if len(input_files) == 0:
        raise RuntimeError(f"can not read a valid `pdb` or `cif` file from {input}")
    logger.info(
        f"will tojson jsons for {len(input_files)} input files with `pdb` or `cif` format."
    )
    output_jsons = []
    os.makedirs(out_dir, exist_ok=True)
    for input_file in input_files:
        stem, _ = os.path.splitext(os.path.basename(input_file))
        pdb_name = stem[:20]
        output_json = os.path.join(out_dir, f"{pdb_name}.json")
        if input_file.endswith(".pdb"):
            with tempfile.NamedTemporaryFile(suffix=".cif") as tmp:
                tmp_cif_file = tmp.name
                pdb_to_cif(input_file, tmp_cif_file)
                cif_to_input_json(
                    tmp_cif_file,
                    assembly_id=assembly_id,
                    altloc=altloc,
                    sample_name=pdb_name,
                    output_json=output_json,
                    include_discont_poly_poly_bonds=include_discont_poly_poly_bonds,
                )
        elif input_file.endswith(".cif"):
            cif_to_input_json(
                input_file,
                assembly_id=assembly_id,
                altloc=altloc,
                output_json=output_json,
                include_discont_poly_poly_bonds=include_discont_poly_poly_bonds,
            )
        else:
            raise RuntimeError(f"can not read a special ligand_file: {input_file}")
        output_jsons.append(output_json)
    logger.info(f"{len(output_jsons)} generated jsons have been saved to {out_dir}.")
    return output_jsons


@click.command(context_settings=CONTEXT_SETTINGS)
@click.option(
    "-i",
    "--input",
    type=str,
    required=True,
    help="JSON or FASTA file for MSA search.",
)
@click.option("-o", "--out_dir", type=str, default="./output", help="Output directory.")
def msa(input: str, out_dir: str) -> Union[str, dict]:
    """
    Perform MSA search using MMseqs2.
    If input is a FASTA file, it should contain protein sequences.

    Args:
        input (str): Path to a JSON or FASTA file.
        out_dir (str): Directory to save MSA results.

    Returns:
        Union[str, dict]: Updated JSON path or dictionary of MSA results.
    """
    init_logging()
    logger.info(f"Run msa with input={input}, out_dir={out_dir}")
    if input.endswith(".json"):
        msa_input_json, _ = update_infer_json(input, out_dir, use_msa=True)
        logger.info(f"msa results have been update to {msa_input_json}")
        return msa_input_json
    elif input.endswith(".fasta"):
        records = list(SeqIO.parse(input, "fasta"))
        protein_seqs = []
        for seq in records:
            protein_seqs.append(str(seq.seq))
        protein_seqs = sorted(protein_seqs)
        msa_res_subdirs = msa_search(protein_seqs, out_dir)
        assert len(msa_res_subdirs) == len(protein_seqs), "msa search failed"
        fasta_msa_res = dict(zip(protein_seqs, msa_res_subdirs))
        logger.info(
            f"msa result is: {fasta_msa_res}, and it has been save to {out_dir}"
        )
        return fasta_msa_res
    else:
        raise RuntimeError(f"only support `json` or `fasta` format, but got : {input}")


# The new msatemplate command first performs MSA search, then performs template search
@click.command(context_settings=CONTEXT_SETTINGS)
@click.option(
    "-i",
    "--input",
    type=str,
    required=True,
    help="JSON file for MSA and template search.",
)
@click.option(
    "-o",
    "--out_dir",
    type=str,
    default="./output",
    help="Output directory.",
)
@search_tool_options(TEMPLATE_SEARCH_TOOLS)
def msatemplate(
    input: str,
    out_dir: str,
    hmmsearch_binary_path: Optional[str],
    hmmbuild_binary_path: Optional[str],
    seqres_database_path: Optional[str],
) -> str:
    """
    Perform MSA search followed by template search.

    Args:
        input (str): Path to the input JSON file.
        out_dir (str): Directory to save MSA and template results.
        hmmsearch_binary_path (Optional[str]): Path to hmmsearch binary.
        hmmbuild_binary_path (Optional[str]): Path to hmmbuild binary.
        seqres_database_path (Optional[str]): Path to sequence database.

    Returns:
        str: Updated JSON file path with template information.
    """
    logger.info(f"Run msa_template with input={input}, out_dir={out_dir}")

    if not input.endswith(".json"):
        raise RuntimeError(
            f"msa_template only supports `json` format, but got: {input}"
        )

    if not os.path.exists(input):
        raise RuntimeError(f"input file {input} does not exist")

    return preprocess_input(
        input_json=input,
        out_dir=out_dir,
        use_msa=True,
        use_template=True,
        use_rna_msa=False,
        hmmsearch_binary_path=hmmsearch_binary_path,
        hmmbuild_binary_path=hmmbuild_binary_path,
        seqres_database_path=seqres_database_path,
    )


# The new inputprep command calls the RNA MSA process after the MSA template process finishes
@click.command(context_settings=CONTEXT_SETTINGS)
@click.option(
    "-i",
    "--input",
    type=str,
    required=True,
    help="JSON file to update with RNA MSA (supports 'json' format only).",
)
@click.option(
    "-o",
    "--out_dir",
    type=str,
    default="./output",
    help="Output directory.",
)
@search_tool_options(TEMPLATE_SEARCH_TOOLS, RNA_MSA_SEARCH_TOOLS)
def inputprep(
    input: str,
    out_dir: str,
    hmmsearch_binary_path: Optional[str],
    hmmbuild_binary_path: Optional[str],
    seqres_database_path: Optional[str],
    nhmmer_binary_path: Optional[str],
    hmmalign_binary_path: Optional[str],
    hmmbuild_rna_binary_path: Optional[str],
    ntrna_database_path: Optional[str],
    rfam_database_path: Optional[str],
    rna_central_database_path: Optional[str],
    nhmmer_n_cpu: Optional[int],
) -> str:
    """
    Perform MSA search, template search, and RNA MSA search sequentially.

    Args:
        input (str): Path to the input JSON file.
        out_dir (str): Directory to save all search results.
        hmmsearch_binary_path (Optional[str]): Path to hmmsearch binary.
        hmmbuild_binary_path (Optional[str]): Path to hmmbuild binary.
        seqres_database_path (Optional[str]): Path to sequence database.
        nhmmer_binary_path (Optional[str]): Path to nhmmer binary.
        hmmalign_binary_path (Optional[str]): Path to hmmalign binary.
        hmmbuild_rna_binary_path (Optional[str]): Path to RNA hmmbuild binary.
        ntrna_database_path (Optional[str]): Path to NT-RNA database.
        rfam_database_path (Optional[str]): Path to Rfam database.
        rna_central_database_path (Optional[str]): Path to RNAcentral database.
        nhmmer_n_cpu (Optional[int]): Number of CPUs for nhmmer.

    Returns:
        str: Final updated JSON file path with all search information.
    """
    logger.info(f"Run inputprep with input={input}, out_dir={out_dir}")

    if not input.endswith(".json"):
        raise RuntimeError(f"inputprep only supports `json` format, but got: {input}")

    if not os.path.exists(input):
        raise RuntimeError(f"input file {input} does not exist")

    return preprocess_input(
        input_json=input,
        out_dir=out_dir,
        use_msa=True,
        use_template=True,
        use_rna_msa=True,
        hmmsearch_binary_path=hmmsearch_binary_path,
        hmmbuild_binary_path=hmmbuild_binary_path,
        seqres_database_path=seqres_database_path,
        nhmmer_binary_path=nhmmer_binary_path,
        hmmalign_binary_path=hmmalign_binary_path,
        hmmbuild_rna_binary_path=hmmbuild_rna_binary_path,
        ntrna_database_path=ntrna_database_path,
        rfam_database_path=rfam_database_path,
        rna_central_database_path=rna_central_database_path,
        nhmmer_n_cpu=nhmmer_n_cpu,
    )


if __name__ == "__main__":
    from runner.cli import register_runtime_commands

    register_runtime_commands(globals())
    opendde_cli()
