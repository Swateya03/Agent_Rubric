"""
Enforce the rule in agentrubric/paths.py: no module builds file paths itself.

Fails if any non-test module (other than paths.py) uses ``__file__`` or a bare
relative default path like "results", "checkpoints", "data" or "outputs".
"""

import ast
import re

from agentrubric import paths

PKG = paths.PACKAGE_DIR
BANNED_STRINGS = re.compile(r'^(\./)?(results|checkpoints|data|outputs)(/.*)?$')


def _source_files():
    for f in sorted(PKG.rglob("*.py")):
        rel = f.relative_to(PKG)
        if rel.parts[0] == "tests" or rel.name == "paths.py":
            continue
        yield f


def test_no_module_uses_dunder_file():
    offenders = []
    for f in _source_files():
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "__file__":
                offenders.append(f"{f.relative_to(PKG)}:{node.lineno}")
    assert not offenders, f"Use agentrubric.paths instead of __file__: {offenders}"


def test_no_bare_relative_default_paths():
    offenders = []
    for f in _source_files():
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if BANNED_STRINGS.match(node.value.strip()):
                    offenders.append(f"{f.relative_to(PKG)}:{node.lineno} {node.value!r}")
    assert not offenders, f"Bare relative paths found (use agentrubric.paths): {offenders}"


def test_layout():
    assert paths.RUBRICS_DIR.is_dir()
    assert paths.SAMPLE_RESPONSES.is_file()
    assert paths.SAMPLE_RESPONSES_SMALL.is_file()
    assert paths.BENCHMARK_EVAL.is_file()
    # Generated files never live inside the package's committed data folder,
    # except the preference export and its splits (by design).
    for p in (paths.PREFERENCE_DB, paths.GOLD_CACHE, paths.PIPELINE_RESULTS, paths.REPORT_HTML):
        assert paths.OUTPUTS_DIR in p.parents
    assert paths.TRAIN_SPLIT.parent == paths.PREFERENCE_PAIRS_JSONL.parent == paths.DATA_DIR


def test_outputs_dir_env_override(monkeypatch, tmp_path):
    import importlib

    monkeypatch.setenv("AGENTRUBRIC_OUTPUTS_DIR", str(tmp_path / "drive"))
    monkeypatch.delenv("TRAINING_OUTPUT_DIR", raising=False)
    reloaded = importlib.reload(paths)
    try:
        assert reloaded.OUTPUTS_DIR == tmp_path / "drive"
        assert reloaded.FINAL_CHECKPOINT == tmp_path / "drive" / "training" / "checkpoints" / "final"
    finally:
        monkeypatch.delenv("AGENTRUBRIC_OUTPUTS_DIR")
        importlib.reload(paths)
