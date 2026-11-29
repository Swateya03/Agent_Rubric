#!/usr/bin/env python
"""
Recompute every number quoted in docs/AUDIT.md from the committed legacy files
in docs/legacy_run/. No API calls, no model. Usage:

    python scripts/audit_legacy_run.py            # prints a JSON report
    python scripts/audit_legacy_run.py --tokens   # also counts tokens with the
                                                  # Qwen/Qwen2-1.5B tokenizer (downloads it;
                                                  # or --tokenizer=PATH for a local copy)
"""
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
L = ROOT / "docs" / "legacy_run"


def jl(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    res = json.loads((L / "pipeline" / "phase3_results.json").read_text(encoding="utf-8"))
    pairs = list(csv.DictReader(open(L / "pipeline" / "pair_scores.csv", encoding="utf-8")))
    train, ev = jl(L / "splits" / "train.jsonl"), jl(L / "splits" / "eval.jsonl")
    state = json.loads((L / "training" / "trainer_state.json").read_text(encoding="utf-8"))
    summ = json.loads((L / "evaluation" / "experiment_summary.json").read_text(encoding="utf-8"))
    log = (L / "training" / "training.log").read_text(encoding="utf-8")
    plog = (L / "pipeline" / "pipeline_40.log").read_text(encoding="utf-8")
    samples = json.loads((ROOT / "agentrubric" / "data" / "sample_responses.json").read_text(encoding="utf-8"))

    golds = [float(p["gold_score"]) for p in pairs]
    ex = {"codefeedback_0014", "codefeedback_0033"}
    clean = [p for p in pairs if p["sample_id"] not in ex]
    ties = [p for p in clean if abs(float(p["chosen_score"]) - float(p["rejected_score"])) < 1e-9]
    nontie = [p for p in clean if p not in ties]
    flips = [p["sample_id"] for p in nontie
             if abs(float(p["rejected_score"]) - float(p["gold_score"])) < abs(float(p["chosen_score"]) - float(p["gold_score"]))]

    out = {
        "pipeline": {
            "samples": len(res),
            "pairs_saved": sum(r["preference_saved"] for r in res),
            "transcripts_flagged": [r["sample_id"] for r in res if r["transcript_flagged"]],
            "hack_detected_final": [r["sample_id"] for r in res if r["hack_detected"]],
            "samples_with_any_hack_retry": [r["sample_id"] for r in res if r["hack_count"] > 0],
            "passed": sum(r["passed"] for r in res),
            "mean_divergence_unflagged": round(statistics.mean(r["divergence_score"] for r in res if not r["transcript_flagged"]), 4),
            "variant_score_exact_0.0": [r["sample_id"] for r in res if not r["transcript_flagged"] and 0.0 in (r["score_variant_a"], r["score_variant_b"])],
            "groq_429_errors_in_log": plog.count("LLM rate limit:"),
        },
        "gold_judge": {
            "distinct_gold_scores": sorted(set(golds)),
            "n": len(golds),
            "responses_over_500_chars": sum(len(s["response"]) > 500 for s in samples),
            "tasks_over_300_chars": sum(len(s["task"]) > 300 for s in samples),
        },
        "pairs": {
            "saved": len(pairs),
            "excluded": sorted(ex),
            "clean": len(clean),
            "ties_equal_scores": len(ties),
            "non_ties": len(nontie),
            "closer_to_gold_flips_label": flips,
        },
        "training": {
            "train_pairs_in_file": len(train),
            "eval_pairs_in_file": len(ev),
            "global_step": state["global_step"],
            "num_train_epochs": state["num_train_epochs"],
            "log_says_filtered_512": "Filtering train >512 tokens" in log,
            "log_says_no_accelerator": "no accelerator is found" in log,
            "log_history_entries": len(state["log_history"]),
        },
        "legacy_eval": {
            "n": len(summ["model_scores"]),
            "distinct_model_scores": sorted(set(summ["model_scores"])),
            "distinct_baseline_scores": sorted(set(summ["baseline_scores"])),
            "distinct_gold_scores": sorted(set(summ["gold_scores"])),
        },
        "benchmark": {},
    }
    bench = jl(ROOT / "agentrubric" / "data" / "benchmarks" / "code_preference_eval.jsonl")
    out["benchmark"] = {
        "n": len(bench),
        "distinct_prompts": len({b["prompt"] for b in bench}),
        "chosen_longer_rate": round(sum(len(b["chosen"]) > len(b["rejected"]) for b in bench) / len(bench), 4),
    }

    if "--tokens" in sys.argv:
        from transformers import AutoTokenizer
        name = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--tokenizer=")), "Qwen/Qwen2-1.5B")
        tok = AutoTokenizer.from_pretrained(name)
        def n_over(rows):
            return sum(
                max(len(tok(r["prompt"] + r["chosen"] + tok.eos_token)["input_ids"]),
                    len(tok(r["prompt"] + r["rejected"] + tok.eos_token)["input_ids"])) > 512
                for r in rows)
        out["training"]["train_pairs_over_512_tokens"] = n_over(train)
        out["training"]["eval_pairs_over_512_tokens"] = n_over(ev)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
