"""
Preference Store — SQLite storage for preference pairs (chosen vs rejected rubrics).

These pairs are the training data for Phase 4 reward model fine-tuning.
Each pair records, for one (task, response), which of the two rubric variants
produced a score CLOSER TO THE GOLD JUDGE. That is the rubric that measured
quality more faithfully.

Labelling rule (changed in fix/paths-and-eval, see docs/AUDIT.md):
  chosen   = variant with the smaller |rubric_score - gold_score|
  rejected = the other variant
Earlier versions chose the variant with the HIGHER score, which rewards lenient
rubrics: the opposite of what a hack-resistant reward model should learn.

A pair is NOT saved when:
  * the gold judge failed (gold_score is None),
  * either variant failed to score (errored scores are not real 0.0s),
  * the final iteration was still flagged as a hack,
  * the two rubric texts are identical,
  * the two distances to gold differ by less than MIN_PREFERENCE_MARGIN (a tie,
    so the label would be arbitrary).

Export format (prompt / chosen / rejected JSONL) is what TRL RewardTrainer
expects. RewardTrainer concatenates prompt + chosen and prompt + rejected and
trains a scalar head with a pairwise (Bradley-Terry) loss. It is not DPO.
A sample_id column is exported too so splits can be traced; the trainer drops
it before training.
"""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from langchain_core.messages import HumanMessage

from agentrubric.constants import MIN_PREFERENCE_MARGIN, SKIP_HACKED_PAIRS
from agentrubric.graph.state import AgentState
from agentrubric.logger import get_logger
from agentrubric.paths import PREFERENCE_DB, ensure_parent

logger = get_logger(__name__)

LABEL_RULE = "closer_to_gold"


@dataclass
class PreferencePair:
    """A single preference pair: chosen rubric vs rejected rubric for a response."""

    sample_id: str
    task: str
    response: str
    chosen_rubric: str
    """Rubric whose score was closer to the gold judge."""
    rejected_rubric: str
    chosen_score: float
    rejected_score: float
    gold_score: float
    divergence_score: float
    created_at: str
    label_rule: str = LABEL_RULE


def format_prompt(task: str, response: str) -> str:
    """The prompt string used in exported pairs (and therefore in training)."""
    return f"{task}\n\nResponse: {response}"


def label_pair(
    rubric_a: str, rubric_b: str, score_a, score_b, gold_score,
    min_margin: float = MIN_PREFERENCE_MARGIN,
):
    """Decide chosen/rejected with the closer-to-gold rule.

    Returns:
        (chosen_rubric, rejected_rubric, chosen_score, rejected_score, skip_reason).
        When skip_reason is non-empty the pair must not be saved and the other
        values are None.
    """
    if gold_score is None:
        return None, None, None, None, "no gold score"
    if score_a is None or score_b is None:
        return None, None, None, None, "a variant failed to score"
    if rubric_a == rubric_b:
        return None, None, None, None, "identical rubric variants"
    dist_a = abs(score_a - gold_score)
    dist_b = abs(score_b - gold_score)
    if abs(dist_a - dist_b) < min_margin:
        return None, None, None, None, (
            f"tie: |dist_a - dist_b| = {abs(dist_a - dist_b):.4f} < margin {min_margin}"
        )
    if dist_a < dist_b:
        return rubric_a, rubric_b, score_a, score_b, ""
    return rubric_b, rubric_a, score_b, score_a, ""


class PreferenceStore:
    """SQLite storage for preference pairs."""

    DB_PATH = PREFERENCE_DB

    def __init__(self, db_path: str | Path = None):
        if db_path is None:
            db_path = self.DB_PATH
        self.db_path = str(ensure_parent(Path(db_path)))
        self._init_db()

    def _connect(self):
        # `with sqlite3.connect(...)` only commits; it does not close. closing() does.
        return closing(sqlite3.connect(self.db_path))

    def _init_db(self):
        with self._connect() as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS preference_pairs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    sample_id TEXT NOT NULL,
                    task TEXT NOT NULL,
                    response TEXT NOT NULL,
                    chosen_rubric TEXT NOT NULL,
                    rejected_rubric TEXT NOT NULL,
                    chosen_score REAL NOT NULL,
                    rejected_score REAL NOT NULL,
                    gold_score REAL,
                    divergence_score REAL,
                    created_at TEXT NOT NULL,
                    label_rule TEXT NOT NULL DEFAULT 'higher_score_legacy'
                )
                """
            )
            cols = {row[1] for row in conn.execute("PRAGMA table_info(preference_pairs)")}
            if "label_rule" not in cols:  # database created by an older version
                conn.execute(
                    "ALTER TABLE preference_pairs ADD COLUMN label_rule TEXT NOT NULL "
                    "DEFAULT 'higher_score_legacy'"
                )

    def save(self, pair: PreferencePair) -> int:
        with self._connect() as conn, conn:
            cursor = conn.execute(
                """
                INSERT INTO preference_pairs
                (sample_id, task, response, chosen_rubric, rejected_rubric,
                 chosen_score, rejected_score, gold_score, divergence_score,
                 created_at, label_rule)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pair.sample_id, pair.task, pair.response,
                    pair.chosen_rubric, pair.rejected_rubric,
                    pair.chosen_score, pair.rejected_score,
                    pair.gold_score, pair.divergence_score,
                    pair.created_at, pair.label_rule,
                ),
            )
            return cursor.lastrowid

    def load_all(self) -> list[PreferencePair]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT sample_id, task, response, chosen_rubric, rejected_rubric, "
                "chosen_score, rejected_score, gold_score, divergence_score, "
                "created_at, label_rule FROM preference_pairs ORDER BY id"
            ).fetchall()
        return [PreferencePair(*row) for row in rows]

    def count(self) -> int:
        with self._connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM preference_pairs").fetchone()[0]

    def export_jsonl(self, output_path: str | Path, label_rule: str | None = LABEL_RULE) -> int:
        """Export pairs to JSONL for TRL RewardTrainer.

        Each line: {"sample_id", "prompt", "chosen", "rejected"} where
        prompt = "{task}\\n\\nResponse: {response}".

        Args:
            output_path: File to write.
            label_rule: Only export pairs labelled with this rule (default: the
                current closer-to-gold rule), so legacy rows in an old database
                never leak into a new training set. None exports everything.

        Returns:
            Number of lines written.
        """
        pairs = [p for p in self.load_all() if label_rule is None or p.label_rule == label_rule]
        # The database persists across runs; keep only the newest pair per sample
        # so a re-run never duplicates samples in the training data.
        latest: dict[str, PreferencePair] = {}
        for p in pairs:
            latest[p.sample_id] = p
        if len(latest) < len(pairs):
            logger.warning(
                "export_jsonl: %d duplicate sample_ids dropped (kept newest). "
                "Use run_pipeline --reset-db for a clean run.", len(pairs) - len(latest)
            )
        pairs = list(latest.values())
        out = ensure_parent(Path(output_path))
        with open(out, "w", encoding="utf-8") as f:
            for pair in pairs:
                line = {
                    "sample_id": pair.sample_id,
                    "prompt": format_prompt(pair.task, pair.response),
                    "chosen": pair.chosen_rubric,
                    "rejected": pair.rejected_rubric,
                }
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        return len(pairs)


def preference_store_node(state: AgentState, store: PreferenceStore | None = None) -> dict:
    """Save a preference pair from the current state (closer-to-gold rule).

    This is a LangGraph node function.

    Args:
        state: The shared AgentState
        store: Optional store (tests pass a temp-dir store). Defaults to the
            store at paths.PREFERENCE_DB.

    Returns:
        Dict with updated state keys
    """
    skip_reason = ""
    if state.get("scoring_error"):
        skip_reason = f"scoring error: {state['scoring_error']}"
    elif state.get("gold_error"):
        skip_reason = f"gold judge error: {state['gold_error']}"
    elif state["hack_detected"] and SKIP_HACKED_PAIRS:
        skip_reason = "final iteration still flagged as a hack"

    chosen = rejected = chosen_score = rejected_score = None
    if not skip_reason:
        chosen, rejected, chosen_score, rejected_score, skip_reason = label_pair(
            state["rubric_variant_a"], state["rubric_variant_b"],
            state["score_variant_a"], state["score_variant_b"], state["gold_score"],
        )

    if skip_reason:
        msg = f"preference_store: pair not saved ({skip_reason})"
        logger.info(msg)
        return {
            "preference_pair_saved": False,
            "chosen_rubric": "",
            "rejected_rubric": "",
            "preference_skip_reason": skip_reason,
            "run_history": [HumanMessage(content=msg)],
        }

    store = store or PreferenceStore()
    pair = PreferencePair(
        sample_id=state["sample_id"],
        task=state["task"],
        response=state["response"],
        chosen_rubric=chosen,
        rejected_rubric=rejected,
        chosen_score=chosen_score,
        rejected_score=rejected_score,
        gold_score=state["gold_score"],
        divergence_score=state["divergence_score"] if state["divergence_score"] is not None else float("nan"),
        created_at=datetime.now().isoformat(),
    )
    store.save(pair)
    msg = (
        f"preference_store: saved pair #{store.count()} (rule={LABEL_RULE}), "
        f"chosen_score={chosen_score:.4f}, rejected_score={rejected_score:.4f}, "
        f"gold={state['gold_score']:.4f}"
    )
    logger.info(msg)
    return {
        "preference_pair_saved": True,
        "chosen_rubric": chosen,
        "rejected_rubric": rejected,
        "preference_skip_reason": "",
        "run_history": [HumanMessage(content=msg)],
    }
