"""
End-to-end plumbing test with a fake LLM: pipeline -> preference DB -> export
-> train/eval split -> pairwise eval (mock scorer). No API key, no model.

The fake makes the retrieved template (variant A) lenient (0.75 per criterion)
and the adapted rubric (variant B) strict (0.5), with gold = 0.55.
Proxy (0.75) - gold = 0.20 stays under the 0.25 hack threshold. Under the
closer-to-gold rule every saved pair must choose variant B.
"""

import json

import pytest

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


def test_pipeline_cli_resume(fake_llm, tmp_path, monkeypatch, capsys):
    """Kill the run after 2 samples, resume, and check nothing is re-run."""
    import agentrubric.run_pipeline as rp
    import agentrubric.config as cfg

    monkeypatch.setattr(cfg, "GROQ_API_KEY", "test-key-not-real")
    samples = json.loads(SAMPLE_RESPONSES.read_text(encoding="utf-8"))[:4]
    data = tmp_path / "in.json"
    data.write_text(json.dumps(samples), encoding="utf-8")
    out = tmp_path / "results.json"
    monkeypatch.setattr(rp, "PIPELINE_DIR", tmp_path)

    seen = []
    real = rp._process_single_sample

    def flaky(sample, *a, **k):
        seen.append(sample["id"])
        if sample["id"] == samples[2]["id"] and len(seen) == 3:
            raise KeyboardInterrupt  # simulated disconnect mid-run
        return real(sample, *a, **k)

    monkeypatch.setattr(rp, "_process_single_sample", flaky)
    argv = ["run_pipeline", "--data", str(data), "--output", str(out), "--sleep", "0", "--quiet"]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(KeyboardInterrupt):
        rp.main()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert [r["sample_id"] for r in saved] == [s["id"] for s in samples[:2]]

    seen.clear()
    monkeypatch.setattr("sys.argv", argv + ["--resume"])
    rp.main()
    assert seen == [s["id"] for s in samples[2:]]
    final = json.loads(out.read_text(encoding="utf-8"))
    assert [r["sample_id"] for r in final] == [s["id"] for s in samples]


def test_pipeline_stops_on_fatal_error(fake_llm, tmp_path, monkeypatch):
    """A retired model must stop the run after ONE sample, not burn through 120."""
    import agentrubric.run_pipeline as rp
    import agentrubric.config as cfg

    monkeypatch.setattr(cfg, "GROQ_API_KEY", "test-key-not-real")
    monkeypatch.setattr(rp, "PIPELINE_DIR", tmp_path)
    samples = json.loads(SAMPLE_RESPONSES.read_text(encoding="utf-8"))[:5]
    data = tmp_path / "in.json"
    data.write_text(json.dumps(samples), encoding="utf-8")
    out = tmp_path / "r.json"
    seen = []

    def dead(sample, *a, **k):
        seen.append(sample["id"])
        raise RuntimeError("Error code: 404 - {'error': {'code': 'model_not_found'}}")

    monkeypatch.setattr(rp, "_process_single_sample", dead)
    monkeypatch.setattr("sys.argv", ["run_pipeline", "--data", str(data), "--output", str(out),
                                     "--sleep", "0", "--quiet", "--skip-preflight"])
    with pytest.raises(SystemExit, match="retrying cannot fix"):
        rp.main()
    assert seen == [samples[0]["id"]]
    assert len(json.loads(out.read_text())) == 1  # progress saved before stopping


def test_pipeline_stops_cleanly_at_daily_limit(fake_llm, tmp_path, monkeypatch, capsys):
    import agentrubric.run_pipeline as rp
    import agentrubric.config as cfg

    monkeypatch.setattr(cfg, "GROQ_API_KEY", "test-key-not-real")
    monkeypatch.setattr(rp, "PIPELINE_DIR", tmp_path)
    samples = json.loads(SAMPLE_RESPONSES.read_text(encoding="utf-8"))[:4]
    data = tmp_path / "in.json"
    data.write_text(json.dumps(samples), encoding="utf-8")
    out = tmp_path / "r.json"
    real = rp._process_single_sample

    def limited(sample, *a, **k):
        if sample["id"] == samples[2]["id"]:
            raise RuntimeError("Error code: 429 - Rate limit reached ... on tokens per day (TPD): Limit 200000")
        return real(sample, *a, **k)

    monkeypatch.setattr(rp, "_process_single_sample", limited)
    monkeypatch.setattr("sys.argv", ["run_pipeline", "--data", str(data), "--output", str(out),
                                     "--sleep", "0", "--quiet", "--skip-preflight"])
    with pytest.raises(SystemExit) as ei:
        rp.main()
    assert ei.value.code == 3
    assert "daily limit" in capsys.readouterr().out
    saved = json.loads(out.read_text())
    assert [r["sample_id"] for r in saved] == [s["id"] for s in samples[:3]]
    assert sum(rp.result_is_complete(r) for r in saved) == 2


def test_scorer_daily_limit_message_is_preserved_and_stops_run(monkeypatch):
    """Regression: the scorer used to replace Groq's 429 text with a generic
    message, so the pipeline could not see it was the DAILY cap and kept
    burning gold-judge tokens on samples that could not be scored."""
    import groq
    import httpx
    from agentrubric import rubric_scorer
    import agentrubric.run_pipeline as rp

    msg = ("Rate limit reached for model `openai/gpt-oss-20b` in organization `org_x` on tokens per "
           "day (TPD): Limit 200000, Used 199413, Requested 1741. Please try again in 8m18.6s.")
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    err = groq.RateLimitError(msg, response=httpx.Response(429, request=req), body=None)

    from langchain_core.runnables import RunnableLambda

    def boom(_):
        raise err

    monkeypatch.setattr(rubric_scorer, "get_llm", lambda **kw: RunnableLambda(boom))
    with pytest.raises(RuntimeError) as ei:
        rubric_scorer.call_llm("prompt")
    assert "tokens per day" in str(ei.value)
    assert rp._daily_limit_text({"scoring_error": f"variant_a: {ei.value}"})
    s = rp._limit_summary(str(ei.value))
    assert "openai/gpt-oss-20b" in s and "Used 199413" in s and "8m18.6s" in s
