"""
Single source of truth for every file path AgentRubric reads or writes.

Rules:
  * Every module imports its paths from here. No module builds a path from
    ``__file__`` or a bare relative string like "results/" or "checkpoints".
    (Enforced by tests/test_paths.py.)
  * Inputs that are committed to git live under ``agentrubric/data/``.
  * Everything a run generates lives under ``OUTPUTS_DIR`` (default
    ``<repo>/outputs``). Set ``AGENTRUBRIC_OUTPUTS_DIR`` to redirect all
    generated files, e.g. to a mounted Google Drive folder on Colab.
  * ``TRAINING_OUTPUT_DIR`` (optional) overrides only the checkpoint folder.

Paths are resolved when this module is imported. Code that changes the env
vars at runtime (tests) should pass explicit paths instead.
"""

from __future__ import annotations

import os
from pathlib import Path

# ── Fixed locations inside the repository ────────────────────────────────────
PACKAGE_DIR = Path(__file__).resolve().parent          # <repo>/agentrubric
REPO_ROOT = PACKAGE_DIR.parent                         # <repo>

RUBRICS_DIR = PACKAGE_DIR / "rubrics"
DATA_DIR = PACKAGE_DIR / "data"                        # committed inputs

# Pipeline inputs (committed)
SAMPLE_RESPONSES = DATA_DIR / "sample_responses.json"          # 40 CodeFeedback samples
SAMPLE_RESPONSES_SMALL = DATA_DIR / "sample_responses_small.json"  # 3 samples for `make run`

# Benchmark (committed): 200 (correct, buggy) code-response pairs.
# NOTE: these are RESPONSE pairs, while the reward model is trained on RUBRIC
# pairs, so this is reported only as an out-of-distribution transfer test.
BENCHMARK_EVAL = DATA_DIR / "benchmarks" / "code_preference_eval.jsonl"

# Preference data. The pipeline exports here; dataset_prep splits here;
# the trainer reads the splits from here. One folder for all three.
PREFERENCE_PAIRS_JSONL = DATA_DIR / "preference_pairs.jsonl"
TRAIN_SPLIT = DATA_DIR / "train.jsonl"
EVAL_SPLIT = DATA_DIR / "eval.jsonl"
SPLIT_MANIFEST = DATA_DIR / "split_manifest.json"


# ── Generated outputs (git-ignored, redirectable) ────────────────────────────
def _env_path(name: str, default: Path) -> Path:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    p = Path(value).expanduser()
    return p if p.is_absolute() else (REPO_ROOT / p)


OUTPUTS_DIR = _env_path("AGENTRUBRIC_OUTPUTS_DIR", REPO_ROOT / "outputs")

# Pipeline (Phase 2+3)
PIPELINE_DIR = OUTPUTS_DIR / "pipeline"
PIPELINE_RESULTS = PIPELINE_DIR / "pipeline_results.json"
# SQLite is unreliable on network/FUSE filesystems (e.g. a mounted Google
# Drive), so the DB location can be set separately: keep it on local disk and
# use run_pipeline --db-backup to copy it to Drive after every sample.
PREFERENCE_DB = _env_path("AGENTRUBRIC_PREFERENCE_DB", PIPELINE_DIR / "preference_pairs.db")

# Single-rubric scoring (Phase 1, rubric_scorer.py CLI)
SCORING_DIR = OUTPUTS_DIR / "scoring"
SCORING_RESULTS = SCORING_DIR / "results.json"

# Training (Phase 4)
TRAINING_DIR = OUTPUTS_DIR / "training"
CHECKPOINTS_DIR = _env_path("TRAINING_OUTPUT_DIR", TRAINING_DIR / "checkpoints")
FINAL_CHECKPOINT = CHECKPOINTS_DIR / "final"
TRAINING_LOGS_DIR = TRAINING_DIR / "logs"
TRAINING_PLOTS_DIR = TRAINING_DIR / "plots"

# Evaluation (Phase 5)
EVALUATION_DIR = OUTPUTS_DIR / "evaluation"
GOLD_CACHE = EVALUATION_DIR / "gold_scores_cache.json"
REPORT_HTML = EVALUATION_DIR / "report.html"

# Logs written by the logger's file handler
LOGS_DIR = OUTPUTS_DIR / "logs"


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (a directory) if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_parent(path: Path) -> Path:
    """Create the parent directory of ``path`` (a file) and return ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
