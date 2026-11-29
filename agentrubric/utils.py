"""
utils.py — Pure helper functions with no dependencies on the agentrubric package.

Import from here for shared utility logic.
Never import from graph/, agents/, or other agentrubric modules here.
"""

from agentrubric.constants import (
    MAX_TASK_DISPLAY,
    MAX_RESPONSE_DISPLAY,
    MAX_RUBRIC_DISPLAY,
    MAX_REASONING_DISPLAY,
)


def truncate(text: str, max_len: int = MAX_TASK_DISPLAY) -> str:
    """Truncate text to max_len characters, adding ellipsis if truncated.

    Args:
        text: The string to truncate.
        max_len: Maximum character length. Defaults to MAX_TASK_DISPLAY (60).

    Returns:
        Original text if len <= max_len, else text[:max_len] + "..."

    Examples:
        truncate("hello world", 5)  → "hello..."
        truncate("hello", 10)       → "hello"
    """
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


def truncate_task(task: str) -> str:
    """Truncate a task string for display using MAX_TASK_DISPLAY."""
    return truncate(task, MAX_TASK_DISPLAY)


def truncate_response(response: str) -> str:
    """Truncate a response string for LLM prompts using MAX_RESPONSE_DISPLAY."""
    return truncate(response, MAX_RESPONSE_DISPLAY)


def truncate_rubric(rubric: str) -> str:
    """Truncate rubric text for debug output using MAX_RUBRIC_DISPLAY."""
    return truncate(rubric, MAX_RUBRIC_DISPLAY)


def truncate_reasoning(reasoning: str) -> str:
    """Truncate criterion reasoning for print_result() using MAX_REASONING_DISPLAY."""
    return truncate(reasoning, MAX_REASONING_DISPLAY)


_THINK_RE = None


def strip_reasoning(text: str) -> str:
    """Remove <think>...</think> blocks some reasoning models put in content."""
    global _THINK_RE
    import re

    if _THINK_RE is None:
        _THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
    return _THINK_RE.sub("", text or "").strip()


def extract_json_object(text: str) -> dict:
    """Parse the first complete JSON object in ``text``.

    Tolerates code fences, <think> blocks and prose around the JSON (reasoning
    models sometimes add a sentence). Raises ValueError if none parses.
    """
    import json

    cleaned = strip_reasoning(text)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(cleaned[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    raise ValueError(f"no JSON object found in: {cleaned[:200]!r}")
