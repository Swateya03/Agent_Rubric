"""
Centralised LLM configuration for all nodes in the graph.

Single source of truth for model names, temperature defaults, and API key
loading. Every LLM-calling file imports get_llm() from here.

Models are chosen PER ROLE, so (a) the gold judge can be a stronger model than
the rubric scorer it checks (proxy vs. gold, as in Gao et al. 2022), and
(b) a long free-tier run spreads its load over two models, because Groq's rate
limits (incl. tokens per day) apply per model.

Defaults (Groq retired llama-3.1-8b-instant for free/dev tiers on 2026-08-16;
see docs/AUDIT.md):
    gold      -> openai/gpt-oss-120b    (independent holistic judge)
    designer  -> openai/gpt-oss-120b    (rubric adaptation)
    scorer    -> openai/gpt-oss-20b     (proxy: rubric-based scoring)
    critic    -> openai/gpt-oss-20b     (only if AGENTRUBRIC_CRITIC_LLM=1)

Override with env vars: GROQ_MODEL (all roles) or GROQ_MODEL_GOLD,
GROQ_MODEL_DESIGNER, GROQ_MODEL_SCORER, GROQ_MODEL_CRITIC (one role).

load_dotenv() is called here once. No other file should call it.
"""

import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from agentrubric.logger import get_logger

load_dotenv()

logger = get_logger(__name__)

ROLES = ("gold", "designer", "scorer", "critic")
_DEFAULT_MODELS = {
    "gold": "openai/gpt-oss-120b",
    "designer": "openai/gpt-oss-120b",
    "scorer": "openai/gpt-oss-20b",
    "critic": "openai/gpt-oss-20b",
}


def model_for(role: str) -> str:
    """Model id for a role: GROQ_MODEL_<ROLE> > GROQ_MODEL > default."""
    if role not in _DEFAULT_MODELS:
        raise ValueError(f"unknown LLM role {role!r}; expected one of {ROLES}")
    return (
        os.getenv(f"GROQ_MODEL_{role.upper()}")
        or os.getenv("GROQ_MODEL")
        or _DEFAULT_MODELS[role]
    )


# Kept for backwards compatibility (logging / old callers): the scorer model.
GROQ_MODEL = model_for("scorer")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# The Groq client retries 429s / transient errors itself (honouring retry-after).
GROQ_MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "8"))
GROQ_TIMEOUT_S = float(os.getenv("GROQ_TIMEOUT_S", "120"))
# gpt-oss models are reasoning models; "low" keeps reasoning tokens (which count
# against the daily token limit) small. Only sent to gpt-oss models.
GROQ_REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")

if not GROQ_API_KEY:
    logger.warning(
        "GROQ_API_KEY not found in environment. "
        "LLM calls will fail. Add it to your .env file."
    )

_llm_cache: dict[tuple[str, float], "ChatGroq"] = {}


def get_llm(temperature: float = 0, role: str = "scorer") -> ChatGroq:
    """Get or create a cached ChatGroq instance for a role.

    Args:
        temperature: 0 for deterministic scoring and judging,
                     0.2 for rubric adaptation in rubric_designer.
        role: one of ROLES; selects the model (see module docstring).
    """
    model = model_for(role)
    key = (model, temperature)
    if key not in _llm_cache:
        kwargs = dict(
            model=model,
            temperature=temperature,
            api_key=GROQ_API_KEY,
            max_retries=GROQ_MAX_RETRIES,
            request_timeout=GROQ_TIMEOUT_S,
        )
        if model.startswith("openai/gpt-oss") and GROQ_REASONING_EFFORT:
            kwargs["reasoning_effort"] = GROQ_REASONING_EFFORT
        _llm_cache[key] = ChatGroq(**kwargs)
    return _llm_cache[key]


FATAL_ERROR_MARKERS = ("model_not_found", "does not exist", "invalid_api_key", "Invalid API Key",
                       "401", "403", "model_decommissioned", "decommissioned")


def is_fatal_llm_error(e: BaseException | str) -> bool:
    """Errors that retrying can never fix (wrong model id, bad key)."""
    text = str(e)
    try:
        import groq
        if isinstance(e, (groq.NotFoundError, groq.AuthenticationError, groq.PermissionDeniedError)):
            return True
    except (ImportError, AttributeError):
        pass
    return any(m in text for m in FATAL_ERROR_MARKERS)


DAILY_LIMIT_MARKERS = ("tokens per day", "(TPD)", "requests per day", "(RPD)")


def is_daily_limit_error(e: BaseException | str) -> bool:
    """Groq's per-day caps: retrying today is pointless; resume tomorrow."""
    text = str(e)
    return any(m in text for m in DAILY_LIMIT_MARKERS)


def preflight(roles=ROLES) -> dict[str, str]:
    """One tiny call per distinct model in use. Raises SystemExit on a fatal error.

    Catches a retired model or a bad key in seconds instead of after 120
    failed samples.
    """
    from langchain_core.messages import HumanMessage

    checked: dict[str, str] = {}
    for role in roles:
        model = model_for(role)
        if model in checked.values():
            checked[role] = model
            continue
        try:
            get_llm(0, role).invoke([HumanMessage(content="Reply with the single word: ok")])
        except Exception as e:  # noqa: BLE001
            if is_fatal_llm_error(e):
                raise SystemExit(
                    f"Groq preflight failed for role '{role}' (model '{model}'): {e}\n"
                    f"Fix the model id (env GROQ_MODEL_{role.upper()} or GROQ_MODEL) or the API key."
                ) from e
            logger.warning("preflight: non-fatal error for %s (%s): %s", role, model, e)
        checked[role] = model
    logger.info("preflight OK: %s", checked)
    return checked
