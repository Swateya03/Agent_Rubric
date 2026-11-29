"""
End-to-end plumbing test with a fake LLM: pipeline -> preference DB -> export
-> train/eval split -> pairwise eval (mock scorer). No API key, no model.

The fake makes the retrieved template (variant A) lenient (0.75 per criterion)
and the adapted rubric (variant B) strict (0.5), with gold = 0.55.
Proxy (0.75) - gold = 0.20 stays under the 0.25 hack threshold. Under the
closer-to-gold rule every saved pair must choose variant B.
"""

import json

from agentrubric.experiments import run_experiment as rx
from agentrubric.flywheel.preference_store import PreferenceStore
from agentrubric.paths import SAMPLE_RESPONSES
from agentrubric.run_pipeline import run_all_samples
from agentrubric.training.dataset_prep import build_dataset, save_splits
from agentrubric.training.reward_trainer import check_splits_fresh


def test_pipeline_to_eval(fake_llm, tmp_path, monkeypatch):
    fake_llm.gold_score = 0.55
    original = fake_llm.__class__.__call__

    def routed(self, inp):
        msg = original(self, inp)
        text = self.calls[-1]
        if '"criteria_scores"' in text:
            score = 0.5 if "(adapted for this task)" in text else 0.75
            data = json.loads(msg.content)
            for c in data["criteria_scores"]:
                c["score"] = score
            msg.content = json.dumps(data)
        return msg

    monkeypatch.setattr(fake_llm.__class__, "__call__", routed)

    samples = json.loads(SAMPLE_RESPONSES.read_text(encoding="utf-8"))[:12]
    results = run_all_samples(samples, sleep_seconds=0, max_iterations=1)
    assert len(results) == 12
    assert not any(r.get("error_type") for r in results), [r.get("error_message") for r in results]

    store = PreferenceStore()  # autouse fixture points this at a temp DB
    pairs = store.load_all()
    assert pairs, "expected some saved pairs"
    assert all(p.chosen_rubric.endswith("(adapted for this task)") for p in pairs)
    assert all(p.chosen_score == 0.5 and p.rejected_score == 0.75 for p in pairs)

    # Samples flagged by the transcript filter or still "hacked" produce no pair.
    for r in results:
        if r["preference_saved"]:
            assert r["preference_skip_reason"] == ""
        else:
            assert r["transcript_flagged"] or r["preference_skip_reason"]

    export = tmp_path / "preference_pairs.jsonl"
    n = store.export_jsonl(export)
    assert n == len(pairs)

    split_dir = tmp_path / "splits"
    save_splits(build_dataset(str(export), train_ratio=0.5, seed=0), split_dir,
                source_path=export, seed=0, train_ratio=0.5)
    check_splits_fresh(split_dir, source_path=export)

    res = rx.run(["heldout"], rx.mock_score_fn, tmp_path / "eval", mock=True, checkpoint=None,
                 n_boot=100, split_paths={"heldout": split_dir / "eval.jsonl"})
    assert res["splits"]["heldout"]["reward_model"]["n"] >= 1
