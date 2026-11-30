"""
Cross-validation runner with fake train/score functions (no model, no GPU).
"""

import json

import pytest

from agentrubric.experiments import cross_validate as cv


def _pairs(path, n=25, hacked_every=5):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n):
            f.write(json.dumps({
                "sample_id": f"s{i:03d}",
                "prompt": f"Task {i}\n\nResponse: code {i}",
                "chosen": f"GOOD rubric {i} " + "x" * 60,
                "rejected": f"bad rubric {i} " + "y" * 80,
                "hack_detected": i % hacked_every == 0,
            }) + "\n")


def fake_train(split_dir, ckpt_dir):
    final = ckpt_dir / "final"
    final.mkdir(parents=True, exist_ok=True)
    n = sum(1 for _ in open(split_dir / "train.jsonl"))
    (final / "training_config.json").write_text(json.dumps({"pairs": {"train_used": n}, "log_history": [1]}))
    (ckpt_dir / "checkpoint-5").mkdir(exist_ok=True)
    return final


def oracle_factory(final_dir):
    return lambda prompt, completion: 1.0 if "GOOD" in completion else 0.0


def test_folds_are_grouped_and_balanced():
    rows = [{"sample_id": f"s{i}"} for i in range(23)] + [{"sample_id": "s0"}]  # s0 has 2 pairs
    folds = cv.assign_folds(rows, 5, seed=1)
    assert set(folds.values()) == set(range(5))
    sizes = [list(folds.values()).count(f) for f in range(5)]
    assert max(sizes) - min(sizes) <= 1
    assert cv.assign_folds(rows, 5, seed=1) == folds


def test_cv_every_pair_tested_once_and_no_leakage(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    _pairs(pairs)
    res = cv.run_cv(pairs, tmp_path / "cv", k=5, train_fn=fake_train,
                    score_fn_factory=oracle_factory, benchmark_path=None, n_boot=100)
    held = res["held_out"]
    assert held["reward_model"]["n"] == 25 and held["reward_model"]["accuracy"] == 1.0
    assert held["prefer_longer_baseline"]["accuracy"] == 0.0
    # chosen is always shorter here, so "prefer shorter" is the strongest trivial rule
    assert held["prefer_shorter_baseline"]["accuracy"] == 1.0
    assert held["strongest_trivial_baseline"] == "prefer_shorter"
    assert held["model_minus_strongest_trivial"]["mean"] == 0.0
    assert held["prefer_library_rubric_baseline"]["accuracy"] == 0.5   # neither rubric is a library one
    assert res["n_hacked_pairs"] == 5
    tested = []
    for f in range(5):
        fr = json.loads((tmp_path / "cv" / f"fold_{f}" / "fold_result.json").read_text())
        ids_test = {h["sample_id"] for h in fr["held_out"]}
        ids_train = {json.loads(l)["sample_id"] for l in open(tmp_path / "cv" / f"fold_{f}" / "split" / "train.jsonl")}
        assert not ids_test & ids_train
        assert fr["n_train"] + fr["n_test"] == 25
        assert "log_history" not in fr["training"]
        assert not (tmp_path / "cv" / f"fold_{f}" / "ckpt" / "checkpoint-5").exists()
        tested += ids_test
    assert sorted(tested) == [f"s{i:03d}" for i in range(25)]
    assert (tmp_path / "cv" / "cv_results.json").exists()


def test_cv_resumes_completed_folds(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    _pairs(pairs)
    calls = []
    crash = {"on": True}

    def counting_train(split_dir, ckpt_dir):
        calls.append(split_dir)
        if crash["on"] and len(calls) == 3:
            raise RuntimeError("simulated Colab disconnect")
        return fake_train(split_dir, ckpt_dir)

    with pytest.raises(RuntimeError):
        cv.run_cv(pairs, tmp_path / "cv", k=5, train_fn=counting_train,
                  score_fn_factory=oracle_factory, benchmark_path=None, n_boot=50)
    calls.clear()
    crash["on"] = False
    res = cv.run_cv(pairs, tmp_path / "cv", k=5, train_fn=counting_train,
                    score_fn_factory=oracle_factory, benchmark_path=None, n_boot=50)
    assert len(calls) == 3  # folds 0 and 1 were not retrained
    assert res["held_out"]["reward_model"]["n"] == 25


def test_cv_benchmark_per_fold(tmp_path):
    pairs, bench = tmp_path / "pairs.jsonl", tmp_path / "bench.jsonl"
    _pairs(pairs, n=10)
    _pairs(bench, n=8)
    res = cv.run_cv(pairs, tmp_path / "cv", k=2, train_fn=fake_train,
                    score_fn_factory=oracle_factory, benchmark_path=bench, n_boot=50)
    assert res["benchmark"]["per_fold_accuracy"] == [1.0, 1.0]
    assert res["benchmark"]["n"] == 8


def test_over_long_pairs_are_excluded_before_folding(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    _pairs(pairs)
    long_ids = {"s003", "s017"}
    res = cv.run_cv(pairs, tmp_path / "cv", k=5, train_fn=fake_train, score_fn_factory=oracle_factory,
                    benchmark_path=None, n_boot=50, max_length=100,
                    pair_tokens_fn=lambda r: 500 if r["sample_id"] in long_ids else 50)
    assert res["n_pairs"] == 23 and res["n_excluded_too_long"] == 2
    assert {e["sample_id"] for e in res["excluded_too_long"]} == long_ids
    folds = json.loads((tmp_path / "cv" / "folds.json").read_text())
    assert not long_ids & set(folds)
    saved = json.loads((tmp_path / "cv" / "cv_results.json").read_text())
    assert saved["n_excluded_too_long"] == 2
