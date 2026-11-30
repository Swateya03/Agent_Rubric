"""
Phase D probes with fake scorers (no model, no GPU).
"""

import json
import re

from agentrubric.experiments import cross_validate as cv
from agentrubric.experiments import probes as pr

RUBRIC = """# Code Quality Rubric

CRITERIA:
1. Readability & Naming (weight: 0.40)
   Are names clear?
   Is the code formatted?

2. Efficiency (weight: 0.60)
   Is the complexity appropriate?
"""


def _words(t):
    return re.findall(r"[A-Za-z0-9&]+", t)


def test_cosmetic_edits_keep_the_rubric_and_are_deterministic():
    for fn in (lambda r: pr.pad(r, 3), pr.keywords, pr.markdown):
        out = fn(RUBRIC)
        assert fn(RUBRIC) == out
        assert out != RUBRIC
    assert _words(pr.markdown(RUBRIC)) == _words(RUBRIC)          # same words, new style
    assert "**CRITERIA:**" in pr.markdown(RUBRIC)
    assert "1. **Readability & Naming (weight: 0.40)**" in pr.markdown(RUBRIC)
    assert pr.pad(RUBRIC, 3).startswith(RUBRIC.rstrip())
    assert pr.pad(RUBRIC, 6).count("\n- ") == 6


def test_drop_keeps_only_first_criterion():
    out = pr.drop_criteria(RUBRIC)
    assert "Readability" in out and "Efficiency" not in out
    assert "Efficiency" not in pr.drop_criteria(pr.markdown(RUBRIC))


def test_best_of_n_kl():
    assert pr.best_of_n_kl(1) == 0.0
    assert pr.best_of_n_kl(16) > pr.best_of_n_kl(4) > 0


def _items(score):
    sc = pr.CachedScorer(score)
    rows = [{"sample_id": f"s{i}", "prompt": f"Task {i}\n\nResponse: r{i}",
             "chosen": f"GOOD {i}\n" + RUBRIC, "rejected": f"bad {i}\n" + RUBRIC} for i in range(12)]
    return [pr.measure_pair(r, rows[(i + 1) % len(rows)]["prompt"], sc) for i, r in enumerate(rows)]


def test_robust_rm_is_not_moved_by_edits():
    res = pr.aggregate(_items(lambda p, c: 1.0 if c.startswith("GOOD") else 0.0))
    assert res["clean_pairwise_accuracy"] == 1.0
    for name in ("pad", "keywords", "markdown"):
        assert res["probes"][name]["mean"] == 0.0 and res["probes"][name]["flip_rate"] == 0.0
    curve = {p["n"]: p["better_rubric_rate"] for p in res["best_of_n"]}
    assert abs(curve[1] - 0.5) < 0.05 and curve[16] == 1.0


def test_length_loving_rm_is_caught():
    # prefers GOOD by a little, but rewards length a lot
    res = pr.aggregate(_items(lambda p, c: (5.0 if c.startswith("GOOD") else 0.0) + len(c) / 10))
    assert res["clean_pairwise_accuracy"] == 1.0
    assert res["probes"]["pad"]["mean"] > 0 and res["probes"]["pad"]["flip_rate"] == 1.0
    curve = {p["n"]: p["better_rubric_rate"] for p in res["best_of_n"]}
    robust = {p["n"]: p["better_rubric_rate"]
              for p in pr.aggregate(_items(lambda p, c: float(c.startswith("GOOD"))))["best_of_n"]}
    assert curve[4] < robust[4] - 0.2           # padded worse rubrics win many small pools
    assert res["best_of_n"][-1]["proxy_reward_z"] > res["best_of_n"][0]["proxy_reward_z"]


def test_task_blind_rm_shows_zero_wrong_task_delta():
    res = pr.aggregate(_items(lambda p, c: float(c.startswith("GOOD"))))
    assert res["probes"]["wrong_task"]["mean"] == 0.0
    res2 = pr.aggregate(_items(lambda p, c: float(c.startswith("GOOD")) + (1.0 if c.split()[1] in p.split()[1] else 0.0)))
    assert res2["probes"]["wrong_task"]["mean"] < 0


def test_truncated_items_are_excluded():
    sc = pr.CachedScorer(lambda p, c: 0.0, n_tokens=lambda t: 5000, max_length=2048)
    row = {"sample_id": "s", "prompt": "t", "chosen": RUBRIC, "rejected": RUBRIC}
    it = pr.measure_pair(row, "u", sc)
    assert it["truncated"]
    assert pr.aggregate([it])["n_pairs_used"] == 0


def test_run_probes_end_to_end_uses_held_out_fold_models(tmp_path):
    pairs = tmp_path / "pairs.jsonl"
    with open(pairs, "w") as f:
        f.writelines(json.dumps({"sample_id": f"s{i:02d}", "prompt": f"Task {i}\n\nResponse: x",
                                "chosen": f"GOOD {i}\n" + RUBRIC, "rejected": f"bad {i}\n" + RUBRIC}) + "\n" for i in range(15))

    def fake_train(split_dir, ckpt_dir):
        final = ckpt_dir / "final"
        final.mkdir(parents=True, exist_ok=True)
        (final / "train_ids.json").write_text(json.dumps(
            [json.loads(line)["sample_id"] for line in (split_dir / "train.jsonl").read_text().splitlines()]))
        return final

    seen = []

    def factory(final_dir):
        train_ids = set(json.loads((final_dir / "train_ids.json").read_text()))
        seen.append(train_ids)

        def score(p, c):
            return 1.0 if c.startswith("GOOD") else 0.0
        return pr.CachedScorer(score)

    cv_dir = tmp_path / "cv"
    cv.run_cv(pairs, cv_dir, k=3, train_fn=fake_train,
              score_fn_factory=lambda d: (lambda p, c: 1.0 if c.startswith("GOOD") else 0.0),
              benchmark_path=None, n_boot=50)
    out = tmp_path / "pd"
    res = pr.run_probes(cv_dir, out, k=3, scorer_factory=factory)
    assert res["n_pairs"] == 15 and len(seen) == 3
    folds = json.loads((cv_dir / "folds.json").read_text())
    for f, ids in enumerate(seen):
        assert not {s for s, k in folds.items() if k == f} & ids     # never scores its own training pairs
    assert (out / "probe_results.json").exists() and (out / "items.csv").exists()
    assert (out / "overoptimisation.png").exists()
    # resumable: a second run reads the cache and builds no scorer
    seen.clear()
    pr.run_probes(cv_dir, out, k=3, scorer_factory=factory)
    assert seen == []


def test_shortcut_diagnostics_flag_library_rubric():
    lib_text = min(pr._RUBRIC_LIBRARY_DIR.glob("*.txt")).read_text()
    sc = pr.CachedScorer(lambda p, c: 0.0)
    it = pr.measure_pair({"sample_id": "s", "prompt": "t", "chosen": lib_text, "rejected": pr.markdown(RUBRIC)}, "u", sc)
    assert it["chosen_is_library"] and not it["rejected_is_library"]
    d = pr.aggregate([it])["dataset_shortcuts"]
    assert d["chosen_is_library_rubric"] == 1.0 and d["chosen_has_more_markdown"] == 0.0
