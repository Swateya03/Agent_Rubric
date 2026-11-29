"""
Phase 5 evaluation — pairwise accuracy of the trained reward model.

The reward model is trained on (prompt, chosen, rejected) pairs, so the honest
test is the same question on pairs it has not seen: does it give the chosen
completion a higher reward than the rejected one?

Two evaluation sets:

  heldout    agentrubric/data/eval.jsonl — held-out RUBRIC pairs from the same
             pipeline (main result). chosen = rubric whose score was closer to
             the gold judge.
  benchmark  agentrubric/data/benchmarks/code_preference_eval.jsonl — 200
             (correct, buggy) code RESPONSE pairs. The reward model never saw
             responses as completions, so this is an OUT-OF-DISTRIBUTION
             TRANSFER TEST; chance-level accuracy is the expected outcome and
             is reported as such, not as a failure of the main result.

For each set we report, with bootstrap 95% CIs:
  * reward model accuracy (a tie counts as half-correct),
  * random baseline (coin flip, seeded),
  * prefer-longer baseline (picks the longer completion; length is the most
    common shortcut a reward model can learn),
  * model minus prefer-longer, paired bootstrap CI.

Usage:
  python -m agentrubric.experiments.run_experiment                  # real model, both sets
  python -m agentrubric.experiments.run_experiment --split heldout
  python -m agentrubric.experiments.run_experiment --mock           # plumbing check only

Without --mock a missing checkpoint is an error; there is no silent fallback.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from agentrubric.logger import add_file_handler, configure_log_level, get_logger
from agentrubric.paths import BENCHMARK_EVAL, EVAL_SPLIT, EVALUATION_DIR, FINAL_CHECKPOINT, ensure_dir

logger = get_logger(__name__)

ScoreFn = Callable[[str, str], float]  # (prompt, completion) -> reward

SPLITS = {
    "heldout": {
        "path": EVAL_SPLIT,
        "label": "held-out rubric pairs (in-distribution, main result)",
        "in_distribution": True,
    },
    "benchmark": {
        "path": BENCHMARK_EVAL,
        "label": "code response pairs (OUT-OF-DISTRIBUTION transfer test)",
        "in_distribution": False,
    },
}


# ── data ─────────────────────────────────────────────────────────────────────
def load_pairs(path: str | Path) -> list[dict]:
    """Load prompt/chosen/rejected rows. Raises on a missing file or bad row."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Eval file not found: {path}")
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in ("prompt", "chosen", "rejected") if k not in row]
            if missing:
                raise ValueError(f"{path}:{i} missing keys {missing}")
            row.setdefault("sample_id", f"{path.stem}_{i:04d}")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


# ── metrics ──────────────────────────────────────────────────────────────────
def pair_outcomes(chosen_scores, rejected_scores, tie_eps: float = 0.0) -> np.ndarray:
    """1.0 if chosen > rejected, 0.0 if lower, 0.5 if |diff| <= tie_eps."""
    c = np.asarray(chosen_scores, dtype=float)
    r = np.asarray(rejected_scores, dtype=float)
    if c.shape != r.shape:
        raise ValueError("chosen and rejected score lists differ in length")
    diff = c - r
    out = np.where(diff > tie_eps, 1.0, 0.0)
    out[np.abs(diff) <= tie_eps] = 0.5
    return out


def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


def summarize(outcomes, n_boot: int = 2000, seed: int = 0) -> dict:
    o = np.asarray(outcomes, dtype=float)
    lo, hi = bootstrap_ci(o, n_boot=n_boot, seed=seed)
    return {
        "n": int(len(o)),
        "accuracy": float(o.mean()) if len(o) else float("nan"),
        "ci95": [lo, hi],
        "n_correct": int((o == 1.0).sum()),
        "n_ties": int((o == 0.5).sum()),
        "n_wrong": int((o == 0.0).sum()),
    }


def random_outcomes(n: int, seed: int = 0) -> np.ndarray:
    rng = random.Random(seed)
    return np.array([1.0 if rng.random() < 0.5 else 0.0 for _ in range(n)])


def length_outcomes(rows: list[dict]) -> np.ndarray:
    """Prefer-longer baseline (characters of the completion)."""
    return pair_outcomes([len(r["chosen"]) for r in rows], [len(r["rejected"]) for r in rows])


def evaluate_pairs(
    score_fn: ScoreFn,
    rows: list[dict],
    n_boot: int = 2000,
    seed: int = 0,
    tie_eps: float = 0.0,
) -> tuple[dict, list[dict]]:
    """Score every pair and compute model + baseline accuracies.

    Returns:
        (metrics dict, per-pair records)
    """
    chosen = [score_fn(r["prompt"], r["chosen"]) for r in rows]
    rejected = [score_fn(r["prompt"], r["rejected"]) for r in rows]
    model = pair_outcomes(chosen, rejected, tie_eps=tie_eps)
    rand = random_outcomes(len(rows), seed=seed)
    longer = length_outcomes(rows)

    diff = model - longer
    lo, hi = bootstrap_ci(diff, n_boot=n_boot, seed=seed)
    metrics = {
        "reward_model": summarize(model, n_boot, seed),
        "random_baseline": summarize(rand, n_boot, seed),
        "prefer_longer_baseline": summarize(longer, n_boot, seed),
        "model_minus_prefer_longer": {"mean": float(diff.mean()), "ci95": [lo, hi]},
        "chosen_is_longer_rate": float(np.mean([len(r["chosen"]) > len(r["rejected"]) for r in rows])),
        "tie_eps": tie_eps,
    }
    per_pair = [
        {
            "sample_id": r["sample_id"],
            "reward_chosen": round(c, 6),
            "reward_rejected": round(j, 6),
            "outcome": float(o),
            "len_chosen": len(r["chosen"]),
            "len_rejected": len(r["rejected"]),
        }
        for r, c, j, o in zip(rows, chosen, rejected, model)
    ]
    return metrics, per_pair


# ── scorers ──────────────────────────────────────────────────────────────────
def mock_score_fn(prompt: str, completion: str) -> float:
    """Fake scorer for plumbing checks: number of words. NOT a model."""
    return float(len(completion.split()))


def load_model_score_fn(checkpoint: str | Path) -> ScoreFn:
    checkpoint = Path(checkpoint)
    if not (checkpoint / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"No trained checkpoint at {checkpoint} (adapter_config.json missing). "
            "Train first, point --checkpoint at it, or use --mock for a plumbing check."
        )
    from agentrubric.training.reward_inference import RewardScorer

    scorer = RewardScorer(str(checkpoint))
    return scorer.score_completion


# ── reporting ────────────────────────────────────────────────────────────────
def fmt_acc(m: dict) -> str:
    lo, hi = m["ci95"]
    return f"{m['accuracy']:.3f}  [95% CI {lo:.3f}, {hi:.3f}]  (n={m['n']}, ties={m['n_ties']})"


def print_report(split: str, info: dict, metrics: dict, mock: bool) -> None:
    print("=" * 72)
    print(f"{'[MOCK — fake word-count scorer, numbers are meaningless] ' if mock else ''}{split}: {info['label']}")
    print("-" * 72)
    print(f"  reward model        : {fmt_acc(metrics['reward_model'])}")
    print(f"  random baseline     : {fmt_acc(metrics['random_baseline'])}")
    print(f"  prefer-longer       : {fmt_acc(metrics['prefer_longer_baseline'])}")
    d = metrics["model_minus_prefer_longer"]
    print(f"  model - longer      : {d['mean']:+.3f}  [95% CI {d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
    print(f"  chosen-is-longer    : {metrics['chosen_is_longer_rate']:.3f}")
    if not info["in_distribution"]:
        print("  note: out-of-distribution transfer test; chance level is the expected outcome.")


def run(
    splits: list[str],
    score_fn: ScoreFn,
    output_dir: str | Path,
    mock: bool,
    checkpoint: str | None,
    n_boot: int = 2000,
    seed: int = 0,
    split_paths: dict[str, Path] | None = None,
) -> dict:
    """Evaluate the given splits and write results. Returns the results dict."""
    output_dir = ensure_dir(Path(output_dir))
    prefix = "mock_" if mock else ""
    results = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mock": mock,
        "checkpoint": None if mock else str(checkpoint),
        "n_bootstrap": n_boot,
        "seed": seed,
        "splits": {},
    }
    for split in splits:
        info = dict(SPLITS[split])
        path = Path((split_paths or {}).get(split, info["path"]))
        rows = load_pairs(path)
        metrics, per_pair = evaluate_pairs(score_fn, rows, n_boot=n_boot, seed=seed)
        print_report(split, info, metrics, mock)
        results["splits"][split] = {
            "label": info["label"],
            "in_distribution": info["in_distribution"],
            "path": str(path),
            **metrics,
        }
        csv_path = output_dir / f"{prefix}pairs_{split}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_pair[0].keys()))
            w.writeheader()
            w.writerows(per_pair)
    out = output_dir / f"{prefix}eval_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("=" * 72)
    print(f"Results written to {out}")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pairwise-accuracy evaluation of the reward model")
    parser.add_argument("--checkpoint", default=str(FINAL_CHECKPOINT))
    parser.add_argument("--split", choices=["heldout", "benchmark", "both"], default="both")
    parser.add_argument("--output", default=str(EVALUATION_DIR))
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--heldout-path", default=str(EVAL_SPLIT), help="Held-out pairs JSONL")
    parser.add_argument("--benchmark-path", default=str(BENCHMARK_EVAL), help="Benchmark pairs JSONL")
    parser.add_argument("--mock", action="store_true",
                        help="Use a fake word-count scorer to test the pipeline. Output files are prefixed mock_.")
    args = parser.parse_args(argv)

    configure_log_level()
    splits = ["heldout", "benchmark"] if args.split == "both" else [args.split]
    if args.mock:
        print("[MOCK MODE] Using a fake word-count scorer. These numbers are not results.")
        score_fn = mock_score_fn
    else:
        try:
            score_fn = load_model_score_fn(args.checkpoint)
        except FileNotFoundError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
    add_file_handler(Path(args.output) / "evaluation.log")
    try:
        run(splits, score_fn, args.output, mock=args.mock, checkpoint=args.checkpoint,
            n_boot=args.n_bootstrap, seed=args.seed,
            split_paths={"heldout": Path(args.heldout_path), "benchmark": Path(args.benchmark_path)})
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        if "eval.jsonl" in str(e):
            print("Make the held-out split first: make export && make splits "
                  "(or run with --split benchmark).", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
