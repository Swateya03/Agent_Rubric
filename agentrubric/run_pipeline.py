"""
AgentRubric Phase 2 + Phase 3 Pipeline — Main entry point.

Runs all samples through the multi-agent LangGraph system:
  - Phase 2: Rubric evaluation with variant scoring
  - Phase 3: Quality filtering, gold judge scoring, hack detection, preference collection
"""

import json
import argparse
import shutil
import time
from pathlib import Path
from agentrubric.graph.graph import run_graph, print_graph_result
from agentrubric.flywheel.preference_store import PreferenceStore
from agentrubric.constants import DEFAULT_HACK_THRESHOLD, DEFAULT_MAX_ITERATIONS
from agentrubric.utils import truncate_task
from agentrubric.logger import get_logger, configure_log_level, add_file_handler

logger = get_logger(__name__)

from agentrubric.paths import SAMPLE_RESPONSES, PIPELINE_RESULTS, PREFERENCE_DB, PREFERENCE_PAIRS_JSONL, PIPELINE_DIR
from agentrubric.constants import GOLD_MIN_STD


def _categorise_error(e: Exception) -> str:
    """Categorise an exception for structured error reporting.

    Returns a short string label for the error type so failures
    can be analysed in batch results without reading raw tracebacks.

    Args:
        e: The exception to categorise.

    Returns:
        A short lowercase label string.
    """
    try:
        import groq
        if isinstance(e, groq.RateLimitError):
            return "rate_limit"
        if isinstance(e, groq.AuthenticationError):
            return "auth_error"
    except ImportError:
        pass

    if isinstance(e, FileNotFoundError):
        return "missing_file"
    if isinstance(e, ValueError):
        return "validation_error"
    if isinstance(e, TimeoutError):
        return "timeout"
    if isinstance(e, json.JSONDecodeError):
        return "json_parse_error"
    return "unknown_error"


def load_samples(path: str) -> list[dict]:
    """Load samples from a JSON file.

    Args:
        path: Path to JSON file containing array of samples

    Returns:
        List of sample dicts with id, task, response

    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If content is not a list
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Sample file not found: {path}")

    content = json.loads(file_path.read_text(encoding="utf-8"))

    if not isinstance(content, list):
        raise ValueError(f"Expected JSON array, got {type(content).__name__}")

    return content


def _process_single_sample(
    sample: dict,
    hack_threshold: float,
    max_iterations: int,
) -> tuple:
    """Run one sample through the full graph pipeline.

    Separated from run_all_samples() so it can be unit tested
    and called independently without the batch loop overhead.

    Args:
        sample: Dict with keys: id, task, response.
        hack_threshold: Passed through to run_graph().
        max_iterations: Passed through to run_graph().

    Returns:
        Tuple of (final_state, thread_id, elapsed_seconds).

    Raises:
        Any exception from run_graph() — caller handles errors.
    """
    start_time = time.time()
    final_state, thread_id = run_graph(
        sample_id=sample["id"],
        task=sample["task"],
        response=sample["response"],
        hack_threshold=hack_threshold,
        max_iterations=max_iterations,
    )
    elapsed = time.time() - start_time
    return final_state, thread_id, elapsed


def _format_result(
    sample: dict,
    final_state,
    thread_id: str,
    elapsed: float,
) -> dict:
    """Build the result dict from a completed graph state.

    Separated from run_all_samples() so result formatting can be
    tested independently from graph execution.

    Args:
        sample: The original sample dict.
        final_state: The AgentState returned by run_graph().
        thread_id: The thread ID used for this run.
        elapsed: Wall-clock seconds the run took.

    Returns:
        Result dict suitable for JSON serialisation and summary reporting.
    """
    # None means "missing / errored" and is written to JSON as null.
    # It is never replaced by 0.0, which would look like a real score.
    r4 = lambda x: None if x is None else round(x, 4)
    score_a = final_state["score_variant_a"]
    score_b = final_state["score_variant_b"]
    current_result = final_state["current_result"]
    if score_a is None and score_b is None:
        winning_variant = None
    elif score_b is None or (score_a is not None and score_a >= score_b):
        winning_variant = "A"
    else:
        winning_variant = "B"

    return {
        "sample_id": sample["id"],
        "task": truncate_task(sample["task"]),
        "score_variant_a": r4(score_a),
        "score_variant_b": r4(score_b),
        "final_score": r4(current_result.overall_score) if current_result else None,
        "passed": current_result.passed if current_result else False,
        "winning_variant": winning_variant,
        "critic_reasoning": final_state["critic_reasoning"],
        "elapsed_seconds": round(elapsed, 2),
        "thread_id": thread_id,
        "gold_score": r4(final_state["gold_score"]),
        "gold_reasoning": final_state.get("gold_reasoning", ""),
        "gold_error": final_state.get("gold_error", ""),
        "scoring_error": final_state.get("scoring_error", ""),
        "divergence_score": r4(final_state["divergence_score"]),
        "hack_detected": final_state["hack_detected"],
        "hack_count": final_state["hack_count"],
        "transcript_quality": round(
            final_state["transcript_quality_score"] or 0.0, 2
        ),
        "transcript_flagged": final_state["transcript_flagged"],
        "preference_saved": final_state["preference_pair_saved"],
        "preference_skip_reason": final_state.get("preference_skip_reason", ""),
    }


def _format_error_result(sample: dict, e: Exception) -> dict:
    """Build a result dict for a failed sample.

    Args:
        sample: The original sample dict.
        e: The exception that caused the failure.

    Returns:
        Result dict with error metadata and zero scores.
    """
    logger.error(
        "Sample %s failed [%s]: %s",
        sample["id"], _categorise_error(e), e
    )
    return {
        "sample_id": sample["id"],
        "task": truncate_task(sample["task"]),
        "score_variant_a": None,
        "score_variant_b": None,
        "final_score": None,
        "passed": False,
        "winning_variant": None,
        "critic_reasoning": "",
        "elapsed_seconds": 0.0,
        "thread_id": "",
        "gold_score": None,
        "divergence_score": None,
        "hack_detected": False,
        "hack_count": 0,
        "transcript_quality": None,
        "transcript_flagged": False,
        "preference_saved": False,
        "error_type": _categorise_error(e),
        "error_message": str(e),
    }


def run_all_samples(
    samples: list[dict],
    verbose: bool = False,
    hack_threshold: float = DEFAULT_HACK_THRESHOLD,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    sleep_seconds: float = 15.0,
    on_result=None,
) -> list[dict]:
    """Run all samples through the graph pipeline (Phase 2 + Phase 3).

    Args:
        samples: List of sample dicts
        verbose: If True, print detailed results for each sample
        hack_threshold: Divergence threshold above which a hack is flagged
        max_iterations: Maximum hack detection loops before giving up
        sleep_seconds: Pause between samples (Groq free-tier rate limit)
        on_result: Optional callback(result_dict) after each sample, used by
            main() to save progress incrementally so a crash loses nothing.

    Returns:
        List of result dicts with scores and metadata
    """
    results = []
    total = len(samples)

    for i, sample in enumerate(samples, 1):
        sample_id = sample.get("id", f"sample_{i}")
        logger.info("Processing %s (%d/%d)...", sample_id, i, total)

        # Rate limit: wait between samples (Groq free tier is token-per-minute limited)
        if i > 1 and sleep_seconds > 0:
            logger.debug("Waiting %.0fs to respect Groq rate limits...", sleep_seconds)
            time.sleep(sleep_seconds)

        try:
            final_state, thread_id, elapsed = _process_single_sample(
                sample, hack_threshold, max_iterations
            )
            result = _format_result(sample, final_state, thread_id, elapsed)
            results.append(result)

            if verbose:
                print_graph_result(final_state)
            else:
                logger.info(
                    "  %s: score=%s, gold=%s, hack=%s, saved=%s %s",
                    sample_id,
                    result["final_score"],
                    result["gold_score"],
                    result["hack_detected"],
                    result["preference_saved"],
                    result["preference_skip_reason"],
                )

        except Exception as e:
            results.append(_format_error_result(sample, e))

        if on_result is not None:
            on_result(results[-1])

        daily = _daily_limit_text(results[-1])
        if daily:
            raise DailyLimitReached(
                f"Stopping: Groq daily limit reached at {sample_id} ({_limit_summary(daily)}). "
                "Progress is saved. The daily budget refills gradually (rolling window); "
                "re-run with --resume later — a few hours gives a partial batch, a day a full one."
            )
        fatal = _fatal_error_text(results[-1])
        if fatal:
            raise FatalLLMError(
                f"Stopping: {sample_id} hit an error that retrying cannot fix ({fatal[:300]}). "
                "Progress so far is saved; fix the model id / API key and re-run with --resume."
            )

    return results


class FatalLLMError(RuntimeError):
    """A wrong model id or bad API key: every further sample would fail too."""


class DailyLimitReached(RuntimeError):
    """Groq tokens/requests-per-day cap hit; remaining samples must wait."""


def _limit_summary(text: str) -> str:
    """'model X: Limit 200000, Used 199413, ... Please try again in 8m18s' (best effort)."""
    import re

    model = re.search(r"model `([^`]+)`", text)
    usage = re.search(r"(Limit \d+, Used \d+, Requested \d+)", text)
    wait = re.search(r"try again in ([0-9hms.]+)", text)
    parts = [f"model {model.group(1)}" if model else "",
             usage.group(1) if usage else "",
             f"Groq says retry in {wait.group(1)}" if wait else ""]
    return "; ".join(p for p in parts if p) or text[:200]


def _daily_limit_text(r: dict) -> str:
    from agentrubric.config import is_daily_limit_error

    for key in ("error_message", "gold_error", "scoring_error"):
        text = r.get(key) or ""
        if text and is_daily_limit_error(text):
            return text
    return ""


def _fatal_error_text(r: dict) -> str:
    from agentrubric.config import is_fatal_llm_error

    for key in ("error_message", "gold_error", "scoring_error"):
        text = r.get(key) or ""
        if text and is_fatal_llm_error(text):
            return text
    return ""


def result_is_complete(r: dict) -> bool:
    """A sample is done if it ran without any LLM/scoring error.

    Flagged transcripts, ties and hacks are complete (re-running gives the same
    answer); errored samples are retried by --resume.
    """
    return not (r.get("error_type") or r.get("gold_error") or r.get("scoring_error"))


def load_previous_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else []


def merge_results(previous: list[dict], new: list[dict], order: list[str]) -> list[dict]:
    """Newest result per sample_id wins; output follows the input sample order."""
    by_id = {r["sample_id"]: r for r in previous}
    by_id.update({r["sample_id"]: r for r in new})
    return [by_id[i] for i in order if i in by_id]


def print_summary_report(results: list[dict]) -> None:
    """Print a formatted summary report of all results (Phase 2 + Phase 3).

    Args:
        results: List of result dicts from run_all_samples
    """
    total = len(results)
    pass_count = sum(1 for r in results if r["passed"])
    fail_count = total - pass_count
    pass_pct = (pass_count / total * 100) if total > 0 else 0
    mean = lambda xs: (sum(xs) / len(xs)) if xs else float("nan")
    avg_score = mean([r["final_score"] for r in results if r["final_score"] is not None])
    avg_time = mean([r["elapsed_seconds"] for r in results])
    errored = sum(1 for r in results if r.get("error_type") or r.get("gold_error") or r.get("scoring_error"))

    # Phase 3 stats
    pairs_saved = sum(1 for r in results if r.get("preference_saved", False))
    hacks_detected = sum(1 for r in results if r.get("hack_detected", False))
    avg_divergence = mean([r["divergence_score"] for r in results if r.get("divergence_score") is not None])
    flagged_count = sum(1 for r in results if r.get("transcript_flagged", False))

    print()
    print("+" + "=" * 50 + "+")
    print("|  AgentRubric Phase 2 + Phase 3 Summary         |")
    print("+" + "=" * 50 + "+")
    print(f"|  Samples run    : {total:<37}|")
    print(f"|  Passed         : {pass_count} ({pass_pct:.0f}%)".ljust(51) + "|")
    print(f"|  Failed         : {fail_count:<37}|")
    print(f"|  Errored        : {errored:<37}|")
    print(f"|  Avg score      : {avg_score:.4f}".ljust(51) + "|")
    print(f"|  Avg time/sample: {avg_time:.1f}s".ljust(51) + "|")
    print("+" + "=" * 50 + "+")
    print("|  Phase 3 Metrics:                              |")
    print(f"|  Preference pairs saved : {pairs_saved:<26}|")
    print(f"|  Hacks detected         : {hacks_detected:<26}|")
    print(f"|  Avg divergence         : {avg_divergence:.4f}".ljust(51) + "|")
    print(f"|  Transcripts flagged    : {flagged_count:<26}|")
    print("+" + "=" * 50 + "+")
    print("| Per-sample breakdown (sorted by score):         |")
    print("+" + "=" * 50 + "+")

    sorted_results = sorted(
        results, key=lambda r: -1.0 if r["final_score"] is None else r["final_score"], reverse=True
    )

    for result in sorted_results:
        sample_id = result["sample_id"]
        score = result["final_score"]
        score_txt = "ERROR " if score is None else f"{score:.4f}"
        status = "[PASS]" if result["passed"] else "[FAIL]"
        variant = result["winning_variant"] or "N/A"
        line = f"| {sample_id:<13} {score_txt}  {status}  variant {variant} won".ljust(51) + "|"
        print(line)

    print("+" + "=" * 50 + "+")


def warn_if_gold_degenerate(results: list[dict]) -> None:
    """Warn loudly if the gold judge gave (nearly) the same score to everything.

    A constant gold score means the closer-to-gold labels carry no information
    about quality (this happened in the legacy run: all 39 gold scores = 0.8).
    """
    golds = [r["gold_score"] for r in results if r.get("gold_score") is not None]
    if len(golds) < 2:
        return
    m = sum(golds) / len(golds)
    std = (sum((g - m) ** 2 for g in golds) / (len(golds) - 1)) ** 0.5
    if std < GOLD_MIN_STD:
        msg = (
            f"WARNING: gold scores have std {std:.4f} < {GOLD_MIN_STD} over {len(golds)} samples "
            f"(mean {m:.3f}). The gold judge is not discriminating; preference labels "
            "derived from it are unreliable."
        )
        logger.warning(msg)
        print(msg)


def main():
    """Parse arguments and run the pipeline (Phase 2 + Phase 3)."""
    parser = argparse.ArgumentParser(
        description="Run AgentRubric Phase 2 + Phase 3 pipeline on sample responses"
    )
    parser.add_argument(
        "--data",
        default=str(SAMPLE_RESPONSES),
        help="Path to samples JSON file",
    )
    parser.add_argument(
        "--output",
        default=str(PIPELINE_RESULTS),
        help="Path to save results JSON",
    )
    parser.add_argument(
        "--hack-threshold",
        type=float,
        default=DEFAULT_HACK_THRESHOLD,
        help=f"Divergence threshold above which a hack is flagged (default {DEFAULT_HACK_THRESHOLD})",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=DEFAULT_MAX_ITERATIONS,
        help=f"Maximum hack detection loops before giving up (default {DEFAULT_MAX_ITERATIONS})",
    )
    parser.add_argument(
        "--export-pairs",
        action="store_true",
        help="If set, export preference pairs to JSONL for Phase 4 training",
    )
    parser.add_argument(
        "--reset-db",
        action="store_true",
        help=f"Delete the preference database ({PREFERENCE_DB}) before running, "
        "so pairs from earlier runs are not mixed into this run's export",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep results already in --output and only run samples that are missing "
        "or errored. Progress is saved after every sample either way.",
    )
    parser.add_argument(
        "--db-backup",
        default=None,
        help="After every sample, copy the preference DB to this path (e.g. on Google Drive). "
        "If the DB is missing locally but the backup exists, it is restored first.",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip the one-call-per-model check at start (not recommended)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most this many pending samples in this invocation",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=15.0,
        help="Seconds to wait between samples (Groq free-tier rate limit). Default 15.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed results for each sample",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress all output except warnings and errors",
    )

    args = parser.parse_args()

    configure_log_level(verbose=args.verbose, quiet=args.quiet)

    from agentrubric.config import GROQ_API_KEY, preflight
    if not GROQ_API_KEY:
        raise SystemExit(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key. "
            "(Refusing to run: every LLM call would fail and no real scores would be produced.)"
        )
    if not args.skip_preflight:
        models = preflight()
        print("Models:", ", ".join(f"{r}={m}" for r, m in models.items()))

    add_file_handler(PIPELINE_DIR / "pipeline.log")

    if args.reset_db and args.resume:
        raise SystemExit("--reset-db and --resume contradict each other; pick one.")
    if args.reset_db and PREFERENCE_DB.exists():
        PREFERENCE_DB.unlink()
        logger.info("Deleted %s (--reset-db)", PREFERENCE_DB)

    backup = Path(args.db_backup) if args.db_backup else None
    if backup and backup.exists() and not PREFERENCE_DB.exists() and not args.reset_db:
        PREFERENCE_DB.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(backup, PREFERENCE_DB)
        logger.info("Restored preference DB from backup %s", backup)

    logger.info("Loading samples...")
    samples = load_samples(args.data)
    order = [s["id"] for s in samples]
    logger.info("Loaded %d samples from %s", len(samples), args.data)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    previous = load_previous_results(output_path) if args.resume else []
    done = {r["sample_id"] for r in previous if result_is_complete(r)}
    pending = [s for s in samples if s["id"] not in done]
    if args.limit is not None:
        pending = pending[: args.limit]
    logger.info("Already complete: %d, to run now: %d", len(done & set(order)), len(pending))

    new_results: list[dict] = []

    def save_progress(result: dict) -> None:
        new_results.append(result)
        merged = merge_results(previous, new_results, order)
        tmp = output_path.with_suffix(output_path.suffix + ".tmp")
        tmp.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        tmp.replace(output_path)  # atomic: a disconnect never leaves a half-written file
        if backup and PREFERENCE_DB.exists():
            backup.parent.mkdir(parents=True, exist_ok=True)
            btmp = backup.with_suffix(backup.suffix + ".tmp")
            shutil.copy2(PREFERENCE_DB, btmp)  # store connections are closed after each write
            btmp.replace(backup)

    logger.info("Running pipeline...")
    try:
        run_all_samples(
            pending,
            verbose=args.verbose,
            hack_threshold=args.hack_threshold,
            max_iterations=args.max_iterations,
            sleep_seconds=args.sleep,
            on_result=save_progress,
        )
    except FatalLLMError as e:
        raise SystemExit(str(e)) from e
    except DailyLimitReached as e:
        print(str(e))
        n_done = sum(1 for r in merge_results(previous, new_results, order) if result_is_complete(r))
        print(f"Complete so far: {n_done}/{len(order)}")
        raise SystemExit(3) from e
    results = merge_results(previous, new_results, order)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print_summary_report(results)
    warn_if_gold_degenerate(results)
    print()
    n_incomplete = sum(1 for r in results if not result_is_complete(r))
    n_missing = len(order) - len(results)
    print(f"Results saved to {output_path}  "
          f"(complete {len(results) - n_incomplete}/{len(order)}, errored {n_incomplete}, not run {n_missing})")
    if n_incomplete or n_missing:
        print("Re-run with --resume to retry errored / missing samples.")
    print()
    n_complete = len(results) - n_incomplete

    # Export preference pairs if requested
    if args.export_pairs:
        store = PreferenceStore()
        export_path = PREFERENCE_PAIRS_JSONL
        n = store.export_jsonl(str(export_path))
        print(f"Exported {n} preference pairs to {export_path}")
        print("Next: python -m agentrubric.training.dataset_prep  (makes train/eval splits)")
        print()

    if pending and n_complete == 0:
        raise SystemExit("No sample completed without errors; see the log. Not continuing.")


if __name__ == "__main__":
    main()
