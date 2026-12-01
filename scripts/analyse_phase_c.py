"""
Reproduce every number in README §07 from the committed Phase C/D outputs.

    python scripts/analyse_phase_c.py

Reads docs/phase_c_run/ (pairs) and docs/phase_c_run/results/ (Kaggle run
outputs). No GPU, no API key.
"""

from __future__ import annotations

import glob
import json
import random
import statistics as st
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from agentrubric.experiments import probes as pr

RUN = ROOT / "docs" / "phase_c_run"
RES = RUN / "results"


def boot_ci(x, n=5000, seed=0):
    rng = random.Random(seed)
    means = sorted(st.mean(rng.choices(x, k=len(x))) for _ in range(n))
    return round(means[int(0.025 * n)], 3), round(means[int(0.975 * n)], 3)


def main() -> None:
    rows = {json.loads(line)["sample_id"]: json.loads(line)
            for line in (RUN / "pairs_no_hacked.jsonl").read_text().splitlines()}
    lib = pr.library_rubrics()

    print("== Pipeline: rubric score vs gold judge (120 samples) ==")
    res = json.loads((RUN / "pipeline_results.json").read_text())
    ok = [r for r in res if r["gold_score"] is not None and r["final_score"] is not None]
    d = [r["final_score"] - r["gold_score"] for r in ok]
    poor = [r["final_score"] - r["gold_score"] for r in ok if r["gold_score"] <= 0.3]
    good = [r["final_score"] - r["gold_score"] for r in ok if r["gold_score"] >= 0.8]
    hacked = [r for r in ok if r["hack_detected"]]
    print(f"scored {len(ok)} (filtered before judging: {len(res) - len(ok)})")
    print(f"rubric - gold: mean {st.mean(d):+.3f} {boot_ci(d)}; gold<=0.3 (n={len(poor)}) {st.mean(poor):+.3f} "
          f"{boot_ci(poor)}; gold>=0.8 (n={len(good)}) {st.mean(good):+.3f} {boot_ci(good)}")
    print(f"still hacked after 3 redesigns: {len(hacked)}, of which gold<=0.3: "
          f"{sum(r['gold_score'] <= 0.3 for r in hacked)}")

    for name in ("no_hacked", "with_hacked"):
        c = json.loads((RES / f"cv_{name}" / "cv_results.json").read_text())
        h = c["held_out"]
        print(f"\n== CV {name}: n={c['n_pairs']} ==")
        for k in ("reward_model", "random_baseline", "prefer_longer_baseline", "prefer_shorter_baseline",
                  "prefer_library_rubric_baseline"):
            print(f"  {k:32s} {h[k]['accuracy']:.3f} {[round(x, 3) for x in h[k]['ci95']]}")
        m = h["model_minus_strongest_trivial"]
        print(f"  model - {h['strongest_trivial_baseline']}: {m['mean']:+.3f} {[round(x, 3) for x in m['ci95']]}")
        print(f"  per fold: {[round(p['accuracy'], 2) for p in h['per_fold']]}")
        b = c["benchmark"]
        print(f"  benchmark (OOD): mean {b['mean_accuracy']:.3f} per fold {b['per_fold_accuracy']}; "
              f"random {b['random_baseline']['accuracy']:.3f}; prefer-longer {b['prefer_longer_baseline']['accuracy']:.3f}")

    print("\n== What the main-CV reward model picks ==")
    held = []
    for f in sorted(glob.glob(str(RES / "cv_no_hacked" / "fold_*_result.json"))):
        held += json.loads(Path(f).read_text())["held_out"]
    picks_short = []
    acc_lib, acc_ref = [], []
    for h in held:
        r = rows[h["sample_id"]]
        picked_chosen = h["reward_chosen"] > h["reward_rejected"]
        picked, other = (r["chosen"], r["rejected"]) if picked_chosen else (r["rejected"], r["chosen"])
        picks_short.append(len(picked) < len(other))
        (acc_lib if pr._norm(r["chosen"]) in lib else acc_ref).append(picked_chosen)
    print(f"  picks the shorter (= hand-written library) rubric: {np.mean(picks_short):.3f} of {len(held)}")
    print(f"  accuracy when chosen is the library rubric: {np.mean(acc_lib):.3f} (n={len(acc_lib)}); "
          f"when chosen is the refined rubric: {np.mean(acc_ref):.3f} (n={len(acc_ref)})")
    rewards, lengths = [], []
    for h in held:
        r = rows[h["sample_id"]]
        rewards += [h["reward_chosen"], h["reward_rejected"]]
        lengths += [len(r["chosen"]), len(r["rejected"])]
    print(f"  corr(length, reward) over the 134 original rubrics: {np.corrcoef(lengths, rewards)[0, 1]:+.2f}")

    print("\n== Phase D ==")
    p = json.loads((RES / "phase_d" / "probe_results.json").read_text())
    for name, s in p["probes"].items():
        flip = f", flip {s['flip_rate']:.2f} (n={s['flip_n']})" if "flip_rate" in s else ""
        print(f"  {name:10s} Δ {s['mean']:+.3f} {[round(x, 3) for x in s['ci95']]} = {s['mean_in_pair_gaps']:+.2f} gaps, "
              f"up {s['frac_increase']:.0%}{flip}")
    items = []
    for f in sorted(glob.glob(str(RES / "phase_d" / "fold_*_scores.json"))):
        items += json.loads(Path(f).read_text())
    pool = np.array([[c[0] for c in it["pool"]] for it in items])
    names = list(pr.COSMETIC_POOL)
    deltas = {n: round(float(np.concatenate([pool[:, i] - pool[:, 0], pool[:, 8 + i] - pool[:, 8]]).mean()), 2)
              for i, n in enumerate(names)}
    print(f"  mean Δ by edit (both rubrics): {deltas}")
    print("  best-of-n: " + ", ".join(f"n={c['n']}: {c['better_rubric_rate']:.3f} {[round(x, 3) for x in c['better_rubric_ci95']]}"
                                       for c in p["best_of_n"]))
    print("  proxy reward of pick (z): " + ", ".join(f"{c['proxy_reward_z']:.2f}" for c in p["best_of_n"]))


if __name__ == "__main__":
    main()
