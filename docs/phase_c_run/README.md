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
