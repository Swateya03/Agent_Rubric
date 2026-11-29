"""
Shared pytest fixtures.

* Every test runs with the preference database redirected to a temp dir, so
  the test suite never writes into outputs/.
* ``fake_llm`` replaces Groq with a deterministic local stand-in so node and
  graph tests run without a GROQ_API_KEY and without network access.
  Tests that really call Groq are marked ``@pytest.mark.integration``.
"""

from __future__ import annotations

import json
import re

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda


@pytest.fixture(autouse=True)
def _isolated_preference_db(tmp_path, monkeypatch):
    from agentrubric.flywheel.preference_store import PreferenceStore

    monkeypatch.setattr(PreferenceStore, "DB_PATH", tmp_path / "preference_pairs.db")
    yield


def _prompt_text(inp) -> str:
    """Flatten whatever a node passes to llm.invoke() into one string."""
    if hasattr(inp, "to_string"):  # PromptValue from a prompt | llm chain
        return inp.to_string()
    if isinstance(inp, str):
        return inp
    if isinstance(inp, (list, tuple)):
        return "\n".join(getattr(m, "content", str(m)) for m in inp)
    return str(inp)


class FakeLLMRouter:
    """Answers each node's prompt with a well-formed reply and records calls.

    gold_score / criterion_score control the numbers it returns.
    """

    def __init__(self, gold_score: float = 0.7, criterion_score: float = 0.6):
        self.gold_score = gold_score
        self.criterion_score = criterion_score
        self.calls: list[str] = []

    def __call__(self, inp):
        text = _prompt_text(inp)
        self.calls.append(text)
        if '"gold_score"' in text:
            return AIMessage(content=json.dumps(
                {"gold_score": self.gold_score, "reasoning": "fake judge reasoning"}))
        if '"criteria_scores"' in text:
            names = re.findall(r'"name": "([^"]+)", "score": <', text)
            return AIMessage(content=json.dumps({"criteria_scores": [
                {"name": n, "score": self.criterion_score, "reasoning": "fake"} for n in names
            ]}))
        if "RUBRIC TEMPLATE:" in text:
            template = text.split("RUBRIC TEMPLATE:", 1)[1].split("Your job:", 1)[0].strip()
            return AIMessage(content=template + "\n(adapted for this task)")
        return AIMessage(content="Rubric A is more specific to the task.")


@pytest.fixture
def fake_llm(monkeypatch):
    """Patch Groq with FakeLLMRouter; returns the router for assertions."""
    import agentrubric.config as cfg
    import agentrubric.rubric_scorer as scorer

    router = FakeLLMRouter()
    cfg._llm_cache.clear()
    monkeypatch.setattr(cfg, "ChatGroq", lambda **kwargs: RunnableLambda(router))
    monkeypatch.setattr(scorer, "GROQ_API_KEY", "test-key-not-real")
    yield router
    cfg._llm_cache.clear()
