# Phase C run data (2026-11-29 → 2026-11-30)

These files are the output of `run_pipeline` on the first 120 CodeFeedback samples
(`notebooks/phase_c_colab.ipynb`, steps 5–8). The models were `openai/gpt-oss-120b`
for the gold judge and designer, and `openai/gpt-oss-20b` for the scorer and critic, all
via Groq. The data is committed here so that training and evaluation can be rerun
anywhere (for example on Kaggle) without Groq calls.

| File | Contents |
|---|---|
| `pipeline_results.json` | one record per sample (120, all complete): gold score, rubric scores, hack flags |
| `pairs_with_hacked.jsonl` | 99 preference pairs (closer-to-gold rule), 31 from samples still flagged as hacked |
| `pairs_no_hacked.jsonl` | the 68 non-hacked pairs, which are the main training/eval set |

Each pair is *(hand-written library rubric, refined rubric)* for one task + response.
See [AUDIT §3.3](../AUDIT.md) for why that matters.

## Training and Phase D outputs (`results/`)

These come from the Kaggle run of `notebooks/phase_c_kaggle.ipynb` on 2026-12-01, at the code commit in
`results/code_commit.txt`, on one Tesla T4, in about 4 h 40 min. Model weights are not included.

| Path | Contents |
|---|---|
| `results/cv_no_hacked/`, `results/cv_with_hacked/` | `cv_results.json` (summary and baselines), `folds.json`, per-fold results including every held-out pair's rewards, and the excluded over-long pair |
| `results/phase_d/` | `probe_results.json`, `items.csv`, and per-fold scores for all probe and best-of-n candidates |

`python scripts/analyse_phase_c.py` reproduces every number in README §07 from these files.
