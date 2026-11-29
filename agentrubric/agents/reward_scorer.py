"""
Reward Scorer node — scores both rubric variants using the Phase 1 LangChain scorer.

This is a LangGraph node, not an agent. It makes no LLM calls itself.
It delegates to score_response() from rubric_scorer.py, which handles
the actual LLM interaction.

What this node does:
  1. Calls score_response() twice — once for rubric_variant_a, once for rubric_variant_b
  2. Compares the two scores
  3. Sets current_result to the winning RubricResult
  4. Increments iteration counter
  5. Writes all results back to state

Why two variants?
  variant_a = the original retrieved rubric template (unchanged)
  variant_b = the LLM-adapted version from rubric_designer
  Scoring both lets rubric_critic compare them and pick the better one.
  This A/B comparison is what drives rubric improvement over iterations.
"""

from agentrubric.graph.state import AgentState
from agentrubric.rubric_scorer import score_response, RubricResult
from langchain_core.messages import HumanMessage
from agentrubric.logger import get_logger

logger = get_logger(__name__)


def result_error(result) -> str | None:
    """Return the error string of a RubricResult, or None if it scored cleanly.

    Uses isinstance so test doubles (MagicMock) without an explicit error
    attribute count as clean results.
    """
    if result is None:
        return "no result"
    err = getattr(result, "error", None)
    return err if isinstance(err, str) and err else None


def score_with_rubric(state: AgentState, rubric_text: str) -> tuple[RubricResult | None, float | None, str]:
    """Score the response using a specific rubric.

    Args:
        state: The shared AgentState
        rubric_text: The rubric to use for scoring

    Returns:
        Tuple of (RubricResult, overall_score, error). On failure the score is
        None and error is non-empty; failures are never reported as 0.0.
    """
    try:
        result = score_response(
            sample_id=state["sample_id"],
            task=state["task"],
            response=state["response"],
            rubric_text=rubric_text,
        )
    except Exception as e:
        logger.warning("score_with_rubric failed: %s", e)
        return None, None, f"{type(e).__name__}: {e}"
    err = result_error(result)
    if err:
        return result, None, err
    return result, result.overall_score, ""


def reward_scorer_node(state: AgentState) -> dict:
    """Score the response using both rubric variants and determine winner.

    This is a LangGraph node function. It reads rubric variants from state
    and returns a dict of only the keys that changed.

    A variant whose scoring failed gets score None and cannot win. If both
    fail, current_result is None and scoring_error explains why; the sample
    then produces no preference pair.

    Args:
        state: The shared AgentState

    Returns:
        Dict with updated state keys
    """
    result_a, score_a, err_a = score_with_rubric(state, state["rubric_variant_a"])
    result_b, score_b, err_b = score_with_rubric(state, state["rubric_variant_b"])

    errors = []
    if err_a:
        errors.append(f"variant_a: {err_a}")
    if err_b:
        errors.append(f"variant_b: {err_b}")

    if score_a is None and score_b is None:
        current_result, winner = None, "none"
    elif score_b is None or (score_a is not None and score_a >= score_b):
        current_result, winner = result_a, "A"
    else:
        current_result, winner = result_b, "B"

    fmt = lambda x: "ERROR" if x is None else f"{x:.4f}"
    return {
        "score_variant_a": score_a,
        "score_variant_b": score_b,
        "current_result": current_result,
        "scoring_error": "; ".join(errors),
        "iteration": state["iteration"] + 1,
        "run_history": [
            HumanMessage(
                content=f"reward_scorer: variant_a={fmt(score_a)}, variant_b={fmt(score_b)}, "
                f"winner={winner}"
            )
        ],
    }
