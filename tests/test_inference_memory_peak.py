import ast
from pathlib import Path
from types import SimpleNamespace

from opendde.model.opendde import OpenDDE


def test_opendde_class_does_not_silently_override_duplicate_methods():
    source_path = Path(__file__).parents[1] / "opendde/model/opendde.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    class_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "OpenDDE"
    )
    methods = [
        node.name
        for node in class_node.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]

    assert len(methods) == len(set(methods))


def test_inference_chunk_table_keeps_attention_scores_bounded():
    from opendde.config.inference import build_inference_config

    configs = build_inference_config()
    model = SimpleNamespace(configs=configs)
    chunk = OpenDDE._get_dynamic_chunk_size
    assert chunk(model, 600) is None
    assert chunk(model, 1024) == 256
    assert chunk(model, 2340) == 64
    assert chunk(model, 4000) == 32
    for n_token in (700, 1024, 1536, 1952, 2560):
        assert chunk(model, n_token) * n_token * n_token <= 450_000_000
