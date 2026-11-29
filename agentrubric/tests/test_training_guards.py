"""
Trainer safety checks (no model download, no training).
"""

import json

import pytest

from agentrubric.training.dataset_prep import build_dataset, save_splits
from agentrubric.training.reward_trainer import check_lengths, check_splits_fresh


class WordTokenizer:
    """Stand-in tokenizer: one token per whitespace-separated word."""
    eos_token = "<eos>"

    def __call__(self, text):
        return {"input_ids": text.split()}


def _write_pairs(path, n=10):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({
                "sample_id": f"s{i}",
                "prompt": f"Task number {i} please\n\nResponse: some code here",
                "chosen": "C" * 60 + f" {i}",
                "rejected": "R" * 60 + f" {i}",
            }) + "\n")


def test_splits_keep_sample_ids_and_manifest(tmp_path):
    src = tmp_path / "pairs.jsonl"
    _write_pairs(src)
    ds = build_dataset(str(src), train_ratio=0.8, seed=1)
    save_splits(ds, tmp_path, source_path=src, seed=1, train_ratio=0.8)
    manifest = json.loads((tmp_path / "split_manifest.json").read_text())
    assert manifest["n_train"] == 8 and manifest["n_eval"] == 2
    assert set(manifest["train_sample_ids"]) | set(manifest["eval_sample_ids"]) == {f"s{i}" for i in range(10)}
    assert check_splits_fresh(tmp_path, source_path=src)["seed"] == 1


def test_stale_split_is_refused(tmp_path):
    src = tmp_path / "pairs.jsonl"
    _write_pairs(src)
    save_splits(build_dataset(str(src)), tmp_path, source_path=src)
    _write_pairs(src, n=12)  # pipeline re-exported after the split
    with pytest.raises(RuntimeError, match="Stale splits"):
        check_splits_fresh(tmp_path, source_path=src)


def test_edited_split_is_refused(tmp_path):
    src = tmp_path / "pairs.jsonl"
    _write_pairs(src)
    save_splits(build_dataset(str(src)), tmp_path, source_path=src)
    with open(tmp_path / "train.jsonl", "a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(RuntimeError, match="changed after it was split"):
        check_splits_fresh(tmp_path, source_path=src)


def test_missing_manifest_is_refused(tmp_path):
    (tmp_path / "train.jsonl").write_text("")
    with pytest.raises(RuntimeError, match="split_manifest.json not found"):
        check_splits_fresh(tmp_path)


def test_check_lengths_counts_pairs_trl_would_drop():
    rows = [
        {"prompt": "a " * 5, "chosen": "b " * 3, "rejected": "c " * 2},     # 9 tokens incl. eos
        {"prompt": "a " * 5, "chosen": "b " * 30, "rejected": "c " * 2},    # 36 tokens
    ]
    st = check_lengths(rows, WordTokenizer(), max_length=10, split="train")
    assert st["n"] == 2 and st["n_over_max_length"] == 1 and st["max_tokens"] == 36


def test_legacy_max_length_would_have_dropped_most_pairs():
    """Documents the legacy bug with the committed legacy split (word count is a
    LOWER bound on token count, so this under-counts the real drop)."""
    from agentrubric.paths import REPO_ROOT

    legacy = REPO_ROOT / "docs" / "legacy_run" / "splits" / "train.jsonl"
    rows = [json.loads(l) for l in legacy.read_text(encoding="utf-8").splitlines() if l.strip()]
    st = check_lengths(rows, WordTokenizer(), max_length=512, split="train")
    assert st["n"] == 31
    assert st["n_over_max_length"] > 0
