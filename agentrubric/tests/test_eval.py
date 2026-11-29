"""
Pairwise-accuracy evaluation, tested with fake models only (no checkpoint).
"""

import json

import numpy as np
import pytest

from agentrubric.experiments import run_experiment as rx


def _rows(n=40):
    # chosen is SHORTER than rejected in every pair, so the prefer-longer
    # baseline is always wrong and a model that keys on a hidden marker is right.
    return [
        {"sample_id": f"p{i}", "prompt": f"task {i}\n\nResponse: x",
         "chosen": "GOOD rubric", "rejected": "a much longer but worse rubric text"}
        for i in range(n)
    ]


def oracle(prompt, completion):
    return 1.0 if "GOOD" in completion else 0.0


def anti_oracle(prompt, completion):
    return -oracle(prompt, completion)


def constant(prompt, completion):
    return 0.0


def test_pair_outcomes_and_ties():
    out = rx.pair_outcomes([1, 0, 2, 5.0], [0, 1, 2, 4.999], tie_eps=0.01)
    assert out.tolist() == [1.0, 0.0, 0.5, 0.5]


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    v = np.array([1, 0, 1, 1, 0, 1, 1, 1, 0, 1], dtype=float)
    a = rx.bootstrap_ci(v, n_boot=500, seed=3)
    b = rx.bootstrap_ci(v, n_boot=500, seed=3)
    assert a == b
    assert a[0] <= v.mean() <= a[1]


@pytest.mark.parametrize("fn,expected", [(oracle, 1.0), (anti_oracle, 0.0), (constant, 0.5)])
def test_accuracy_of_fake_models(fn, expected):
    metrics, per_pair = rx.evaluate_pairs(fn, _rows(), n_boot=200)
    assert metrics["reward_model"]["accuracy"] == pytest.approx(expected)
    assert len(per_pair) == 40
    if fn is constant:
        assert metrics["reward_model"]["n_ties"] == 40


def test_baselines():
    metrics, _ = rx.evaluate_pairs(oracle, _rows(200), n_boot=200)
    assert metrics["prefer_longer_baseline"]["accuracy"] == 0.0
    assert metrics["chosen_is_longer_rate"] == 0.0
    assert 0.35 < metrics["random_baseline"]["accuracy"] < 0.65
    d = metrics["model_minus_prefer_longer"]
    assert d["mean"] == pytest.approx(1.0) and d["ci95"][0] > 0


def test_run_writes_labelled_mock_outputs(tmp_path):
    held = tmp_path / "eval.jsonl"
    bench = tmp_path / "bench.jsonl"
    for p in (held, bench):
        p.write_text("\n".join(json.dumps(r) for r in _rows(10)), encoding="utf-8")
    res = rx.run(["heldout", "benchmark"], rx.mock_score_fn, tmp_path / "out", mock=True,
                 checkpoint=None, n_boot=100, split_paths={"heldout": held, "benchmark": bench})
    assert res["mock"] is True
    assert (tmp_path / "out" / "mock_eval_results.json").exists()
    assert (tmp_path / "out" / "mock_pairs_heldout.csv").exists()
    assert not (tmp_path / "out" / "eval_results.json").exists()
    assert res["splits"]["benchmark"]["in_distribution"] is False


def test_missing_checkpoint_fails_hard(tmp_path, capsys):
    code = rx.main(["--checkpoint", str(tmp_path / "nope"), "--output", str(tmp_path / "o")])
    assert code == 2
    assert "No trained checkpoint" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_benchmark_file_is_loadable():
    from agentrubric.paths import BENCHMARK_EVAL

    rows = rx.load_pairs(BENCHMARK_EVAL)
    assert len(rows) == 200


def test_missing_key_rejected(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps({"prompt": "x", "chosen": "y"}), encoding="utf-8")
    with pytest.raises(ValueError):
        rx.load_pairs(p)
