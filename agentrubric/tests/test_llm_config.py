"""
Model-per-role config, fatal-error detection, preflight and tolerant parsing.
"""

import pytest

from agentrubric import config
from agentrubric.utils import extract_json_object, strip_reasoning


def test_default_models_avoid_retired_llama(monkeypatch):
    for v in ("GROQ_MODEL", "GROQ_MODEL_GOLD", "GROQ_MODEL_SCORER", "GROQ_MODEL_DESIGNER", "GROQ_MODEL_CRITIC"):
        monkeypatch.delenv(v, raising=False)
    models = {r: config.model_for(r) for r in config.ROLES}
    assert models["gold"] == "openai/gpt-oss-120b"
    assert models["scorer"] == "openai/gpt-oss-20b"
    assert not any("llama-3.1-8b-instant" in m for m in models.values())


def test_role_override_precedence(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "all-model")
    monkeypatch.setenv("GROQ_MODEL_GOLD", "gold-model")
    assert config.model_for("gold") == "gold-model"
    assert config.model_for("scorer") == "all-model"
    with pytest.raises(ValueError):
        config.model_for("nope")


def test_reasoning_effort_only_for_gpt_oss(monkeypatch):
    seen = []
    monkeypatch.setattr(config, "ChatGroq", lambda **kw: seen.append(kw) or object())
    config._llm_cache.clear()
    monkeypatch.setenv("GROQ_MODEL_SCORER", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_MODEL_GOLD", "qwen/some-model")
    config.get_llm(0, "scorer")
    config.get_llm(0, "gold")
    config._llm_cache.clear()
    assert seen[0]["reasoning_effort"] == "low"
    assert "reasoning_effort" not in seen[1]


def test_fatal_error_detection():
    msg = ("Error code: 404 - {'error': {'message': 'The model `llama-3.1-8b-instant` does not exist "
           "or you do not have access to it.', 'code': 'model_not_found'}}")
    assert config.is_fatal_llm_error(msg)
    assert not config.is_fatal_llm_error("Error code: 429 - rate_limit_exceeded")


def test_preflight_aborts_on_retired_model(monkeypatch):
    class Dead:
        def invoke(self, msgs):
            raise RuntimeError("Error code: 404 - model_not_found")

    monkeypatch.setattr(config, "get_llm", lambda t, role: Dead())
    with pytest.raises(SystemExit, match="preflight failed"):
        config.preflight()


def test_preflight_ok(fake_llm):
    out = config.preflight()
    assert set(out) == set(config.ROLES)


def test_extract_json_tolerates_prose_and_think():
    raw = '<think>hmm 0.8?</think>Sure! Here you go:\n```json\n{"gold_score": 0.42, "reasoning": "x"}\n```'
    assert extract_json_object(raw) == {"gold_score": 0.42, "reasoning": "x"}
    assert strip_reasoning("<think>a</think> rubric") == "rubric"
    with pytest.raises(ValueError):
        extract_json_object("no json here")


def test_critic_llm_off_by_default(fake_llm):
    from agentrubric.agents.rubric_critic import rubric_critic_node
    from agentrubric.graph.state import create_initial_state

    s = create_initial_state("t", "Write a function.", "def f(): pass")
    s.update(rubric_variant_a="A rubric", rubric_variant_b="B rubric", score_variant_a=0.4, score_variant_b=0.6)
    out = rubric_critic_node(s)
    assert out["winning_rubric"] == "B rubric"
    assert "LLM critique disabled" in out["critic_reasoning"]
    assert fake_llm.calls == []
