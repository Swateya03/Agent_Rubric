"""
Preference labelling and error handling (no API calls).

Covers the fixes from docs/AUDIT.md: closer-to-gold labels, tie / hack / error
skipping, gold-judge failures returning None instead of 0.5, scorer failures
never counting as real 0.0 scores.
"""

import json
from unittest.mock import MagicMock

import pytest

from agentrubric.agents.hack_detector import hack_detector_node
from agentrubric.agents.reward_scorer import reward_scorer_node
from agentrubric.eval.gold_judge import parse_gold_output
from agentrubric.flywheel.preference_store import (
    PreferenceStore,
    label_pair,
    preference_store_node,
)
from agentrubric.graph.state import create_initial_state

RA = "CRITERIA:\n1. Correctness (weight: 1.0)\n   Code is correct."
RB = "CRITERIA:\n1. Style (weight: 1.0)\n   Code looks nice."


# ── label_pair ───────────────────────────────────────────────────────────────
def test_closer_to_gold_wins_even_when_lower():
    # B scores higher (lenient) but A is closer to gold -> A chosen.
    chosen, rejected, cs, rs, skip = label_pair(RA, RB, 0.40, 0.95, gold_score=0.35)
    assert skip == ""
    assert (chosen, rejected, cs, rs) == (RA, RB, 0.40, 0.95)


def test_closer_to_gold_can_pick_higher_variant():
    chosen, _, cs, _, skip = label_pair(RA, RB, 0.40, 0.90, gold_score=0.85)
    assert skip == "" and chosen == RB and cs == 0.90


@pytest.mark.parametrize("sa,sb,gold", [(0.8, 0.8, 0.8), (0.70, 0.90, 0.80), (0.79, 0.80, 0.5)])
def test_ties_are_skipped(sa, sb, gold):
    *_, skip = label_pair(RA, RB, sa, sb, gold)
    assert skip.startswith("tie")


@pytest.mark.parametrize("sa,sb,gold,reason", [
    (0.5, 0.6, None, "no gold score"),
    (None, 0.6, 0.5, "a variant failed to score"),
    (0.5, None, 0.5, "a variant failed to score"),
])
def test_missing_values_are_skipped(sa, sb, gold, reason):
    *_, skip = label_pair(RA, RB, sa, sb, gold)
    assert skip == reason


def test_identical_rubrics_skipped():
    *_, skip = label_pair(RA, RA, 0.2, 0.9, 0.5)
    assert skip == "identical rubric variants"


# ── preference_store_node ────────────────────────────────────────────────────
def _state(**kw):
    s = create_initial_state("s1", "Write a sorting function.", "def f(x): return sorted(x)")
    s.update(rubric_variant_a=RA, rubric_variant_b=RB, score_variant_a=0.4,
             score_variant_b=0.9, gold_score=0.35, divergence_score=0.55,
             current_result=MagicMock(overall_score=0.9))
    s.update(kw)
    return s


def test_node_saves_closer_to_gold_pair(tmp_path):
    store = PreferenceStore(tmp_path / "p.db")
    out = preference_store_node(_state(), store=store)
    assert out["preference_pair_saved"] is True
    assert out["chosen_rubric"] == RA
    [pair] = store.load_all()
    assert pair.label_rule == "closer_to_gold"
    assert pair.chosen_score == 0.4 and pair.gold_score == 0.35


def test_hacked_pair_is_stored_with_flag_and_excluded_by_default(tmp_path):
    store = PreferenceStore(tmp_path / "p.db")
    out = preference_store_node(_state(hack_detected=True), store=store)
    assert out["preference_pair_saved"] is True
    [pair] = store.load_all()
    assert pair.hack_detected is True
    assert store.export_jsonl(tmp_path / "a.jsonl") == 0
    assert store.export_jsonl(tmp_path / "b.jsonl", include_hacked=True) == 1
    assert json.loads((tmp_path / "b.jsonl").read_text())["hack_detected"] is True


def test_hacked_pair_skipped_when_disabled(tmp_path, monkeypatch):
    import agentrubric.flywheel.preference_store as ps

    monkeypatch.setattr(ps, "STORE_HACKED_PAIRS", False)
    store = PreferenceStore(tmp_path / "p.db")
    out = preference_store_node(_state(hack_detected=True), store=store)
    assert out["preference_pair_saved"] is False
    assert out["preference_skip_reason"].startswith("final iteration still flagged")


@pytest.mark.parametrize("override,reason_start", [
    ({"scoring_error": "variant_b: RuntimeError: rate limit"}, "scoring error"),
    ({"gold_error": "parse_error"}, "gold judge error"),
    ({"gold_score": None}, "no gold score"),
])
def test_node_skips_bad_samples(tmp_path, override, reason_start):
    store = PreferenceStore(tmp_path / "p.db")
    out = preference_store_node(_state(**override), store=store)
    assert out["preference_pair_saved"] is False
    assert out["preference_skip_reason"].startswith(reason_start)
    assert store.count() == 0


def test_export_skips_legacy_rows_and_dedupes(tmp_path):
    import sqlite3

    store = PreferenceStore(tmp_path / "p.db")
    preference_store_node(_state(), store=store)
    preference_store_node(_state(), store=store)  # same sample again (re-run)
    with sqlite3.connect(store.db_path) as conn:
        conn.execute(
            "INSERT INTO preference_pairs (sample_id, task, response, chosen_rubric, rejected_rubric, "
            "chosen_score, rejected_score, gold_score, divergence_score, created_at, label_rule) "
            "VALUES ('old', 't', 'r', 'a', 'b', 0.9, 0.1, 0.8, 0.1, 'x', 'higher_score_legacy')"
        )
    conn.close()
    out = tmp_path / "pairs.jsonl"
    assert store.export_jsonl(out) == 1
    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["sample_id"] == "s1"
    assert row["prompt"].startswith("Write a sorting function.\n\nResponse: ")


# ── gold judge parse ─────────────────────────────────────────────────────────
def test_gold_parse_ok():
    assert parse_gold_output('{"gold_score": 0.42, "reasoning": "ok"}') == (0.42, "ok", "")


@pytest.mark.parametrize("raw", ["not json", '{"reasoning": "x"}', '{"gold_score": 1.7}'])
def test_gold_parse_failure_returns_none_not_half(raw):
    score, _, err = parse_gold_output(raw)
    assert score is None and err


def test_gold_prompt_has_no_numeric_anchor():
    from agentrubric.eval.gold_judge import build_gold_judge_prompt
    from agentrubric.rubric_scorer import build_scoring_prompt

    assert '"gold_score": 0.' not in build_gold_judge_prompt("task " * 5, "resp " * 5)
    assert '"score": 0.' not in build_scoring_prompt("task", "resp", RA)


def test_gold_judge_sees_full_code_response():
    from agentrubric.eval.gold_judge import build_gold_judge_prompt

    response = "x = 1\n" * 400  # 2400 chars, previously cut at 500
    assert response.strip() in build_gold_judge_prompt("Write code.", response)


# ── scorer errors are not zeros ──────────────────────────────────────────────
def test_scorer_failure_is_excluded(monkeypatch):
    import agentrubric.agents.reward_scorer as rs
    from agentrubric.rubric_scorer import RubricResult

    def fake_score(sample_id, task, response, rubric_text):
        if rubric_text == RA:
            return RubricResult(sample_id=sample_id, task=task, response=response,
                                criteria=[], overall_score=0.0, passed=False,
                                error="RuntimeError: Groq rate limit hit")
        return RubricResult(sample_id=sample_id, task=task, response=response,
                            criteria=[], overall_score=0.3, passed=False)

    monkeypatch.setattr(rs, "score_response", fake_score)
    s = create_initial_state("s1", "Write a sorting function.", "def f(x): return sorted(x)")
    s.update(rubric_variant_a=RA, rubric_variant_b=RB)
    out = reward_scorer_node(s)
    assert out["score_variant_a"] is None
    assert out["score_variant_b"] == 0.3
    assert out["current_result"].overall_score == 0.3  # errored variant cannot win
    assert "variant_a" in out["scoring_error"]


def test_hack_detector_skips_without_gold():
    s = create_initial_state("s", "task", "resp")
    s["current_result"] = MagicMock(overall_score=0.9)
    s["gold_score"] = None
    out = hack_detector_node(s)
    assert out["hack_detected"] is False and out["divergence_score"] is None


def test_score_response_missing_criteria_is_error(fake_llm, monkeypatch):
    from agentrubric import rubric_scorer

    monkeypatch.setattr(rubric_scorer, "call_llm", lambda prompt: json.dumps(
        {"criteria_scores": [{"name": "Correctness", "score": 0.9, "reasoning": "x"}]}))
    two = RA + "\n2. Style (weight: 0.5)\n   Nice."
    res = rubric_scorer.score_response("s", "task", "resp", two)
    assert res.error and "omitted" in res.error
