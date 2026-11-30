"""
K-fold cross-validated pairwise accuracy for the reward model.

With ~100 preference pairs, a single 80/20 split leaves ~20 test pairs and a
very wide confidence interval. Cross-validation trains K models; each is tested
on the pairs it did not see, so every pair is a test pair exactly once.

    python -m agentrubric.experiments.cross_validate \
        --pairs outputs/pipeline/pairs_no_hacked.jsonl --name no_hacked --folds 5

Per fold:   split (grouped by sample_id) -> train (reward_trainer.train) ->
            score held-out pairs (and, optionally, the 200-pair benchmark)
Resumable:  a fold with fold_result.json is skipped on re-run.
Reported:   pooled accuracy over all pairs with a bootstrap 95% CI, per-fold
            accuracies, random and prefer-longer baselines on the same pairs,
            and the benchmark transfer accuracy per fold.

Note on the CI: it resamples pairs. It does not include the variance from
training K different models, so it is a lower bound on total uncertainty;
per-fold accuracies are reported so that spread is visible too.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import shutil
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from agentrubric.experiments.run_experiment import (
    bootstrap_ci,
    length_outcomes,
    load_pairs,
    pair_outcomes,
    random_outcomes,
    summarize,
)
from agentrubric.logger import add_file_handler, configure_log_level, get_logger
from agentrubric.paths import (
    BENCHMARK_EVAL,
    OUTPUTS_DIR,
    PREFERENCE_PAIRS_JSONL,
    ensure_dir,
)

logger = get_logger(__name__)

CV_DIR = OUTPUTS_DIR / "cv"

TrainFn = Callable[[Path, Path], Path]          # (split_dir, ckpt_dir) -> final checkpoint dir
ScoreFnFactory = Callable[[Path], Callable]     # final checkpoint dir -> (prompt, completion) -> reward


# ── folds ────────────────────────────────────────────────────────────────────
def assign_folds(rows: list[dict], k: int, seed: int = 0) -> dict[str, int]:
    """Map sample_id -> fold. All pairs of one sample share a fold (no leakage)."""
    ids = sorted({r["sample_id"] for r in rows})
    if len(ids) < k:
        raise ValueError(f"Only {len(ids)} samples for {k} folds")
    rng = random.Random(seed)
    rng.shuffle(ids)
    return {sid: i % k for i, sid in enumerate(ids)}


def write_fold_split(rows: list[dict], folds: dict[str, int], fold: int, split_dir: Path, source: Path) -> tuple[list, list]:
    from datasets import Dataset, DatasetDict

    from agentrubric.training.dataset_prep import save_splits

    keys = ("sample_id", "prompt", "chosen", "rejected")
    train = [{k: r[k] for k in keys} for r in rows if folds[r["sample_id"]] != fold]
    test = [{k: r[k] for k in keys} for r in rows if folds[r["sample_id"]] == fold]
    save_splits(DatasetDict({"train": Dataset.from_list(train), "eval": Dataset.from_list(test)}),
                split_dir, source_path=source)
    return train, test


# ── over-long pairs ──────────────────────────────────────────────────────────
def filter_long_pairs(rows: list[dict], pair_tokens: Callable[[dict], int], max_length: int):
    """Split rows into (kept, excluded) by the token length TRL will see.

    The trainer refuses to start when any pair is over max_length (TRL would drop it
    silently). For CV that pair could land in any fold, so it is excluded up front, the
    same way for every fold, and reported in cv_results.json.
    """
    kept, excluded = [], []
    for r in rows:
        n = pair_tokens(r)
        (excluded if n > max_length else kept).append((r, n))
    return [r for r, _ in kept], [{"sample_id": r["sample_id"], "tokens": n} for r, n in excluded]


def make_pair_tokens_fn():
    """prompt + max(chosen, rejected) + EOS, tokenised exactly like reward_trainer.check_lengths."""
    from transformers import AutoTokenizer

    from agentrubric.training.lora_config import ModelConfig

    tok = AutoTokenizer.from_pretrained(ModelConfig().model_name)
    eos = tok.eos_token or ""
    return lambda r: max(len(tok(r["prompt"] + r[k] + eos)["input_ids"]) for k in ("chosen", "rejected"))


# ── default (real) train / score ─────────────────────────────────────────────
def make_real_train_fn(epochs: int, lr: float, max_length: int, quick_test: bool, seed: int) -> TrainFn:
    def train_fn(split_dir: Path, ckpt_dir: Path) -> Path:
        from agentrubric.training.lora_config import ModelConfig
        from agentrubric.training.reward_trainer import TrainingConfig, train

        cfg = TrainingConfig(num_train_epochs=epochs, learning_rate=lr, max_length=max_length,
                             quick_test=quick_test, seed=seed)
        cfg.output_dir = str(ckpt_dir)
        cfg.save_strategy = "no"  # only the final adapter is needed
        return Path(train(data_path=split_dir, model_cfg=ModelConfig(), train_cfg=cfg))
    return train_fn


def real_score_fn_factory(final_dir: Path):
    from agentrubric.training.reward_inference import RewardScorer

    return RewardScorer(str(final_dir)).score_completion


def _free_gpu():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ── main loop ────────────────────────────────────────────────────────────────
def run_cv(
    pairs_path: Path,
    out_dir: Path,
    k: int = 5,
    seed: int = 0,
    train_fn: TrainFn | None = None,
    score_fn_factory: ScoreFnFactory = real_score_fn_factory,
    benchmark_path: Path | None = BENCHMARK_EVAL,
    n_boot: int = 2000,
    keep_checkpoints: bool = False,
    pair_tokens_fn: Callable[[dict], int] | None = None,
    max_length: int = 2048,
) -> dict:
    pairs_path, out_dir = Path(pairs_path), ensure_dir(Path(out_dir))
    rows = load_pairs(pairs_path)
    excluded: list[dict] = []
    if pair_tokens_fn is not None:
        rows, excluded = filter_long_pairs(rows, pair_tokens_fn, max_length)
        if excluded:
            logger.warning("Excluding %d pair(s) longer than max_length=%d tokens: %s",
                           len(excluded), max_length, excluded)
    (out_dir / "excluded_too_long.json").write_text(json.dumps(excluded, indent=2), encoding="utf-8")
    folds = assign_folds(rows, k, seed)
    (out_dir / "folds.json").write_text(json.dumps(folds, indent=2), encoding="utf-8")
    bench = load_pairs(benchmark_path) if benchmark_path else None
    if train_fn is None:
        train_fn = make_real_train_fn(epochs=3, lr=2e-5, max_length=2048, quick_test=False, seed=42)

    for fold in range(k):
        fdir = ensure_dir(out_dir / f"fold_{fold}")
        result_path = fdir / "fold_result.json"
        if result_path.exists():
            logger.info("fold %d: already done, skipping (%s)", fold, result_path)
            continue
        logger.info("fold %d/%d: training", fold + 1, k)
        _, test = write_fold_split(rows, folds, fold, fdir / "split", pairs_path)
        final_dir = train_fn(fdir / "split", fdir / "ckpt")
        score = score_fn_factory(final_dir)
        logger.info("fold %d: scoring %d held-out pairs", fold, len(test))
        held = [{"sample_id": r["sample_id"], "reward_chosen": score(r["prompt"], r["chosen"]),
                 "reward_rejected": score(r["prompt"], r["rejected"])} for r in test]
        bench_acc = None
        if bench is not None:
            logger.info("fold %d: scoring %d benchmark pairs", fold, len(bench))
            bo = pair_outcomes([score(b["prompt"], b["chosen"]) for b in bench],
                               [score(b["prompt"], b["rejected"]) for b in bench])
            bench_acc = float(bo.mean())
        training_record = {}
        cfg_path = Path(final_dir) / "training_config.json"
        if cfg_path.exists():
            training_record = json.loads(cfg_path.read_text(encoding="utf-8"))
            training_record.pop("log_history", None)
        result = {"fold": fold, "n_train": len(rows) - len(test), "n_test": len(test),
                  "held_out": held, "benchmark_accuracy": bench_acc, "training": training_record}
        tmp = result_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        tmp.replace(result_path)
        del score
        _free_gpu()
        if not keep_checkpoints:
            for sub in Path(fdir / "ckpt").glob("checkpoint-*"):
                shutil.rmtree(sub, ignore_errors=True)

    res = aggregate(rows, out_dir, k, bench, n_boot=n_boot, seed=seed, pairs_path=pairs_path)
    res["n_excluded_too_long"] = len(excluded)
    res["excluded_too_long"] = excluded
    res["max_length"] = max_length
    (out_dir / "cv_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def aggregate(rows, out_dir: Path, k: int, bench, n_boot: int, seed: int, pairs_path: Path) -> dict:
    fold_results = [json.loads((out_dir / f"fold_{f}" / "fold_result.json").read_text(encoding="utf-8"))
                    for f in range(k)]
    by_id = {r["sample_id"]: r for r in rows}
    scored = [h for fr in fold_results for h in fr["held_out"]]
    test_rows = [by_id[h["sample_id"]] for h in scored]
    model = pair_outcomes([h["reward_chosen"] for h in scored], [h["reward_rejected"] for h in scored])
    longer = length_outcomes(test_rows)
    shorter = 1.0 - longer  # ties (0.5) stay 0.5
    from agentrubric.experiments.probes import _norm, library_rubrics

    lib = library_rubrics()
    library = np.array([1.0 if _norm(r["chosen"]) in lib else 0.0 if _norm(r["rejected"]) in lib else 0.5
                        for r in test_rows])
    trivial = {"prefer_longer": longer, "prefer_shorter": shorter, "prefer_library_rubric": library}
    strongest_name = max(trivial, key=lambda k: trivial[k].mean())
    diff = model - longer
    diff_strong = model - trivial[strongest_name]
    per_fold = []
    for fr in fold_results:
        o = pair_outcomes([h["reward_chosen"] for h in fr["held_out"]], [h["reward_rejected"] for h in fr["held_out"]])
        per_fold.append({"fold": fr["fold"], "n_test": fr["n_test"], "accuracy": float(o.mean()),
                         "benchmark_accuracy": fr["benchmark_accuracy"],
                         "pairs_used_in_training": (fr.get("training") or {}).get("pairs", {}).get("train_used")})
    results = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pairs_file": str(pairs_path),
        "n_pairs": len(rows),
        "n_samples": len({r["sample_id"] for r in rows}),
        "n_hacked_pairs": sum(1 for r in rows if r.get("hack_detected")),
        "folds": k,
        "held_out": {
            "label": "cross-validated held-out rubric pairs (in-distribution, main result)",
            "reward_model": summarize(model, n_boot, seed),
            "random_baseline": summarize(random_outcomes(len(model), seed), n_boot, seed),
            "prefer_longer_baseline": summarize(longer, n_boot, seed),
            "model_minus_prefer_longer": {"mean": float(diff.mean()),
                                          "ci95": list(bootstrap_ci(diff, n_boot=n_boot, seed=seed))},
            # Every pair is (hand-written library rubric, refined rubric). Short, plain library rubrics
            # are a shortcut an RM can learn, so compare against the strongest trivial rule too.
            "prefer_shorter_baseline": summarize(shorter, n_boot, seed),
            "prefer_library_rubric_baseline": summarize(library, n_boot, seed),
            "strongest_trivial_baseline": strongest_name,
            "model_minus_strongest_trivial": {"mean": float(diff_strong.mean()),
                                              "ci95": list(bootstrap_ci(diff_strong, n_boot=n_boot, seed=seed))},
            "chosen_is_longer_rate": float(np.mean([len(r["chosen"]) > len(r["rejected"]) for r in test_rows])),
            "per_fold": per_fold,
            "ci_note": "bootstrap over pairs; excludes variance from training K models",
        },
    }
    if bench is not None:
        accs = [fr["benchmark_accuracy"] for fr in fold_results]
        results["benchmark"] = {
            "label": "Code-Preference-Pairs (OUT-OF-DISTRIBUTION transfer test)",
            "n": len(bench),
            "per_fold_accuracy": accs,
            "mean_accuracy": float(np.mean(accs)),
            "min_accuracy": float(np.min(accs)),
            "max_accuracy": float(np.max(accs)),
            "random_baseline": summarize(random_outcomes(len(bench), seed), n_boot, seed),
            "prefer_longer_baseline": summarize(length_outcomes(bench), n_boot, seed),
        }
    (out_dir / "cv_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print_cv_report(results)
    return results


def _fmt(m):
    return f"{m['accuracy']:.3f} [95% CI {m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}] (n={m['n']}, ties={m['n_ties']})"


def print_cv_report(res: dict) -> None:
    h = res["held_out"]
    print("=" * 76)
    print(f"{res['folds']}-fold CV on {res['n_pairs']} pairs from {res['n_samples']} samples "
          f"({res['n_hacked_pairs']} hacked pairs included) — {res['pairs_file']}")
    print("-" * 76)
    print(f"  reward model   : {_fmt(h['reward_model'])}")
    print(f"  random         : {_fmt(h['random_baseline'])}")
    print(f"  prefer-longer  : {_fmt(h['prefer_longer_baseline'])}")
    d = h["model_minus_prefer_longer"]
    print(f"  model - longer : {d['mean']:+.3f} [95% CI {d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
    if "prefer_shorter_baseline" in h:
        print(f"  prefer-shorter : {_fmt(h['prefer_shorter_baseline'])}")
        print(f"  prefer-library : {_fmt(h['prefer_library_rubric_baseline'])}")
        d = h["model_minus_strongest_trivial"]
        print(f"  model - {h['strongest_trivial_baseline']}: {d['mean']:+.3f} "
              f"[95% CI {d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
    print("  per fold       : " + ", ".join(f"{p['accuracy']:.2f} (n={p['n_test']})" for p in h["per_fold"]))
    if "benchmark" in res:
        b = res["benchmark"]
        print(f"  benchmark (OOD): mean {b['mean_accuracy']:.3f} over folds "
              f"[min {b['min_accuracy']:.3f}, max {b['max_accuracy']:.3f}]; "
              f"prefer-longer {b['prefer_longer_baseline']['accuracy']:.3f}")
    print("=" * 76)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="K-fold cross-validated reward-model evaluation")
    p.add_argument("--pairs", default=str(PREFERENCE_PAIRS_JSONL))
    p.add_argument("--name", required=True, help="Run name; results go to <outputs>/cv/<name>/")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0, help="Fold assignment seed")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--no-benchmark", action="store_true")
    p.add_argument("--quick-test", action="store_true", help="10 training steps per fold (plumbing only)")
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--allow-cpu", action="store_true", help="Train on CPU anyway (very slow)")
    args = p.parse_args(argv)

    if not args.quick_test and not args.allow_cpu:
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("No GPU found. In Colab: Runtime -> Change runtime type -> T4 GPU, then "
                             "Run all again (progress is kept). Use --allow-cpu to train on CPU anyway.")

    configure_log_level()
    out_dir = ensure_dir(CV_DIR / args.name)
    add_file_handler(out_dir / "cv.log")
    run_cv(
        Path(args.pairs), out_dir, k=args.folds, seed=args.seed,
        train_fn=make_real_train_fn(args.epochs, args.lr, args.max_length, args.quick_test, seed=42),
        benchmark_path=None if args.no_benchmark else BENCHMARK_EVAL,
        n_boot=args.n_bootstrap,
        pair_tokens_fn=make_pair_tokens_fn(),
        max_length=args.max_length,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
