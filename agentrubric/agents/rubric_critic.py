"""
Rubric Critic agent — compares variant rubrics and explains the winner.

This node:
  1. Looks at both variant scores
  2. Uses the LLM to explain which rubric is better
  3. Sets the winning rubric as the new active_rubric
"""

import math

from agentrubric.graph.state import AgentState
from agentrubric.config import get_llm
from langchain_core.messages import HumanMessage
from agentrubric.utils import truncate_response, truncate_rubric
from agentrubric.logger import get_logger
from agentrubric.utils import strip_reasoning
from agentrubric.constants import CRITIC_USE_LLM

logger = get_logger(__name__)


def build_critic_prompt(
    task: str,
    response: str,
    rubric_a: str,
    rubric_b: str,
    score_a: float,
    score_b: float,
) -> str:
    """Build a prompt asking the LLM to compare two rubrics.

    Args:
        task: The task/question
        response: The model response
        rubric_a: First rubric text
        rubric_b: Second rubric text
        score_a: Score produced by rubric A
        score_b: Score produced by rubric B

    Returns:
        A prompt string for the LLM critic
    """
    task_short = truncate_response(task)
    response_short = truncate_response(response)

    # NaN marks a variant that failed to score; it can never be the winner.
    if math.isnan(score_b) or (not math.isnan(score_a) and score_a >= score_b):
        winner = "A"
    else:
        winner = "B"

    return f"""You are a rubric expert. Compare these two rubrics for evaluating a response.

TASK:
{task_short}

RESPONSE:
{response_short}

RUBRIC A:
{rubric_a}

Score with Rubric A: {score_a:.4f}

RUBRIC B:
{rubric_b}

Score with Rubric B: {score_b:.4f}

Your task:
Explain in ONE SENTENCE why rubric {winner} is better for this task, or if the scores
are equal, which rubric's criteria are more precisely tailored to this task domain.

Return ONLY the one-sentence explanation, no JSON, no lists, no commentary."""


def rubric_critic_node(state: AgentState) -> dict:
    """Compare rubric variants and explain the winner.

    This is a LangGraph node function. It reads variant scores from state
    and returns a dict of only the keys that changed.

    Args:
        state: The shared AgentState

    Returns:
        Dict with updated state keys
    """
    score_a = state["score_variant_a"]
    score_b = state["score_variant_b"]

    if score_a is None and score_b is None:
        msg = "rubric_critic: skipped (both variants failed to score)"
        logger.info(msg)
        return {
            "winning_rubric": "",
            "critic_reasoning": "",
            "run_history": [HumanMessage(content=msg)],
        }

    # An errored variant (score None) can never win.
    if score_b is None or (score_a is not None and score_a >= score_b):
        winning_rubric = state["rubric_variant_a"]
        winner_label = "A"
        winning_score = score_a
    else:
        winning_rubric = state["rubric_variant_b"]
        winner_label = "B"
        winning_score = score_b

    if not CRITIC_USE_LLM:
        # The critic's sentence is commentary only: labels and routing never use
        # it. Skipping the call saves ~2k tokens/sample of the daily Groq budget.
        sa = "ERROR" if score_a is None else f"{score_a:.4f}"
        sb = "ERROR" if score_b is None else f"{score_b:.4f}"
        reasoning = f"Variant {winner_label} scored higher (A={sa}, B={sb}); LLM critique disabled."
        msg = f"rubric_critic: winner=variant_{winner_label} (score={winning_score:.4f}). {reasoning}"
        logger.info(msg)
        return {
            "winning_rubric": winning_rubric,
            "active_rubric": winning_rubric,
            "critic_reasoning": reasoning,
            "run_history": [HumanMessage(content=msg)],
        }

    llm = get_llm(temperature=0, role="critic")

    prompt = build_critic_prompt(
        task=state["task"],
        response=state["response"],
        rubric_a=state["rubric_variant_a"],
        rubric_b=state["rubric_variant_b"],
        score_a=score_a if score_a is not None else float("nan"),
        score_b=score_b if score_b is not None else float("nan"),
    )

    reasoning = strip_reasoning(llm.invoke([HumanMessage(content=prompt)]).content)

    msg = (
        f"rubric_critic: winner=variant_{winner_label} "
        f"(score={winning_score:.4f}). Reasoning: {reasoning}"
    )
    logger.info(msg)

    return {
        "winning_rubric": winning_rubric,
        "active_rubric": winning_rubric,
        "critic_reasoning": reasoning,
        "run_history": [HumanMessage(content=msg)],
    }
