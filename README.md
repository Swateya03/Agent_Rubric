<div align="center">

# 🎯 AgentRubric

### Multi-agent rubric design, reward-hack detection, and a LoRA reward model trained on the agents' preferences

![LangGraph](https://img.shields.io/badge/LangGraph-7--Node%20StateGraph-58a6ff?style=for-the-badge)
![Vectorless RAG](https://img.shields.io/badge/Vectorless%20RAG-BM25-3fb950?style=for-the-badge)
![Hack Detection](https://img.shields.io/badge/Reward%20Hack-Detection-f85149?style=for-the-badge)

![LoRA](https://img.shields.io/badge/LoRA%20fp32-Qwen2--1.5B-bc8cff?style=for-the-badge)
![Eval](https://img.shields.io/badge/Eval-pairwise%20accuracy%20%2B%2095%25%20CI-d29922?style=for-the-badge)
![Pipeline](https://img.shields.io/badge/Pipeline-Groq%20API%20key%20required-f0883e?style=for-the-badge)
![Tests](https://img.shields.io/badge/155%20unit%20tests-run%20offline-39d3f0?style=for-the-badge)

<br>

<a href="assets/agentrubric_intro.mp4">
  <img src="assets/agentrubric_teaser.gif" width="720" alt="Animated intro: a hack alarm fires on a lenient rubric, and the rubric closer to the gold judge is stamped CHOSEN">
</a>

<sub>▶ <a href="assets/agentrubric_intro.mp4"><b>Watch the 72-second intro</b></a> (with sound). It follows one real sample, <code>codefeedback_0004</code>, from the Phase C run; every score on screen comes from that run's log.</sub>

</div>

---

A LangGraph multi-agent system that designs, scores and iterates on reward rubrics for LLM outputs, flags rubric scores that drift from an independent gold judge (a reward-hacking signal), and turns the result into preference pairs for training a reward model.

**Pipeline:** transcript filtering → gold judging → rubric design (BM25 retrieval) → dual-variant scoring → critique → hack detection (with retry loop) → preference storage → LoRA reward-model training → pairwise-accuracy evaluation.

> **📌 Status.** An audit of the first end-to-end run found that it does not support any claim about reward-model quality: training silently used 3 of 31 pairs, and the gold judge gave every sample the same score. Those results are withdrawn. The bugs are fixed (see **[docs/AUDIT.md](docs/AUDIT.md)**), and a fresh 120-sample run is in progress. **Results pending.**

---

## 📑 Table of Contents

| Overview | Pipeline | Training & Evaluation | Project |
|---|---|---|---|
| [What this demonstrates](#-01--what-this-project-demonstrates) | [Multi-agent graph](#-03--multi-agent-orchestration) | [Preference labels](#-05--how-preference-pairs-are-labelled) | [Project structure](#-08--project-structure) |
| [Quick start & commands](#-02--quick-start--commands) | [Components](#-04--project-components) | [Reward model training](#-06--reward-model-training) | [Audit](#-09--audit-of-the-first-run) |
| [AgentRubric at scale *(concept)*](#-agentrubric-at-scale-concept) | | [Evaluation & results](#-07--evaluation-and-results) | [Limitations](#-10--limitations-and-future-work) · [References](#-11--references) |

---

## 🏗 01 — What This Project Demonstrates

| | Capability | Detail |
|---|---|---|
| 🕸 | **LangGraph orchestration** | 7-node multi-agent system with conditional routing and a hack-triggered retry loop |
| 🔍 | **Vectorless RAG** | BM25 retrieval over rubric templates: deterministic, no embedding drift |
| 🛡 | **Reward-hack detection** | Proxy (rubric) score vs. rubric-free gold judge; divergence ≥ 0.25 triggers a redesign |
| 🧠 | **Reward-model training** | TRL `RewardTrainer`, Qwen2-1.5B + LoRA (r=8) in fp32, with guards against silent data loss |
| 🧪 | **Honest evaluation** | Pairwise accuracy with bootstrap CIs against random and prefer-longer baselines; an out-of-distribution benchmark kept separate |

---

## 🚀 02 — Quick Start & Commands

```bash
pip install -r requirements.txt
cp .env.example .env        # add GROQ_API_KEY (free at console.groq.com)
make test                   # unit tests use a fake LLM: no key or network needed
make run                    # 3-sample pipeline run (needs GROQ_API_KEY)
```

| What you want | Command |
|---|---|
| ▶️ 3-sample pipeline run | `make run` (`make verbose` / `make quiet`) |
| 📤 Full 40-sample run + export pairs | `make export` |
| ✂️ Train/eval split (+ manifest) | `make splits` |
| 🧠 Train the reward model (GPU recommended) | `make train` |
| 🔧 10-step trainer plumbing check | `make train-smoke` |
| 📊 Pairwise-accuracy evaluation | `make eval` (`make eval-mock` = fake scorer, plumbing only) |
| 🔁 5-fold cross-validated accuracy | `make cv` |
| 🖼 HTML report | `make report` |
| ✅ Tests / code checks | `make test` / `make verify` |

All file locations come from [`agentrubric/paths.py`](agentrubric/paths.py). Committed inputs are in `agentrubric/data/`; everything generated goes to `outputs/` (git-ignored). Set `AGENTRUBRIC_OUTPUTS_DIR` to send outputs elsewhere, e.g. Google Drive on Colab.

> **🪟 Windows:** without `make`, run the commands in the [Makefile](Makefile) directly.

---

## 🕸 03 — Multi-Agent Orchestration

The core is a **LangGraph StateGraph with 7 nodes** and conditional edges that enable agentic retry loops when reward hacks are detected:

```
┌────────────┐   ┌────────────┐   ┌────────────────┐   ┌───────────────┐
│ transcript │ → │    gold    │ → │     rubric     │ → │    reward     │
│   filter   │   │   judge    │   │    designer    │   │    scorer     │
│ quality QC │   │ rubric-free│   │ BM25 retrieval │   │ both variants │
└────────────┘   └────────────┘   └────────────────┘   └───────────────┘
                                          ▲                     │
                                          │ retry if hack       ▼
                                          │              ┌──────────────┐
                                   ┌──────┴──────┐       │    rubric    │
                                   │    hack     │  ←    │    critic    │
                                   │  detector   │       │ picks winner │
                                   └──────┬──────┘       └──────────────┘
                                          │ no hack
                                          ▼
                                   ┌─────────────┐
                                   │ preference  │
                                   │    store    │
                                   │   SQLite    │
                                   └─────────────┘
```

| Node | Role |
|---|---|
| `transcript_filter` | Quality check (flags low-quality inputs) |
| `gold_judge` | Independent reference scorer (rubric-free) |
| `rubric_designer` | Generates/adapts evaluation criteria via BM25 retrieval |
| `reward_scorer` | Scores both rubric variants (original + adapted) |
| `rubric_critic` | Compares variants, selects winner |
| `hack_detector` | Detects divergence between proxy and gold scores |
| `preference_store` | Saves a chosen/rejected rubric pair to SQLite (rules in §05) |

Errors never become scores. A failed LLM call or unparseable judge output is recorded as an error, the variant cannot win, and the sample produces no pair.

---

## 🧩 04 — Project Components

| Area | Files | What it does |
|---|---|---|
| Scoring | `rubric_scorer.py` | Grades a response per rubric criterion (JSON from the LLM, validated with Pydantic); weighted overall score |
| Graph | `graph/graph.py`, `graph/conditional_edges.py` | The 7-node StateGraph and its two routing decisions |
| Agents | `agents/rubric_designer.py`, `reward_scorer.py`, `rubric_critic.py`, `hack_detector.py` | Retrieve + adapt rubric, score both variants, explain the winner, measure divergence |
| Gold judge | `eval/gold_judge.py` | Rubric-free holistic score (no numeric anchor in the prompt; sees the full response) |
| Flywheel | `flywheel/preference_store.py`, `transcript_filter.py` | Quality gate; closer-to-gold preference labels; JSONL export for TRL |
| Training | `training/dataset_prep.py`, `reward_trainer.py`, `reward_inference.py` | Splits with a sha256 manifest; LoRA reward model; inference in the exact training format |
| Evaluation | `experiments/run_experiment.py`, `dashboard/visualize.py` | Pairwise accuracy + CIs + baselines; self-contained HTML report |
| Paths | `paths.py` | The only place file paths are defined (enforced by a test) |

---

## 🏷 05 — How Preference Pairs Are Labelled

For each sample the pipeline has two rubrics: **A** (retrieved template) and **B** (LLM-adapted). Each produces a score for the same response, and the gold judge gives an independent score.

* **chosen** = the rubric whose score is **closer to the gold judge**; **rejected** = the other.
* The pair is **skipped** if:
  * the two distances differ by less than 0.02 (a tie),
  * the gold judge or either variant errored,
  * the rubrics are identical,
  * the final iteration is still flagged as a hack.

The first version chose the *higher*-scoring rubric, which rewards lenient rubrics. See [AUDIT §1.3](docs/AUDIT.md).

---

## 🧠 06 — Reward Model Training

| Parameter | Value |
|---|---|
| 🤖 Base model | `Qwen/Qwen2-1.5B` with a scalar sequence-classification head |
| 🔧 Fine-tuning | **LoRA** r=8, α=16 on q/k/v/o projections; weights in **fp32**; no quantization (so not QLoRA) |
| 📝 Input | `"{task}\n\nResponse: {response}"` + rubric + EOS (TRL concatenates prompt + completion) |
| 📏 Max length | 2048 tokens; the trainer **stops** if any pair is longer instead of letting TRL drop it |
| 🔁 Schedule | 3 epochs, effective batch 8 (1 × 8 accumulation), lr 2e-5 cosine, warmup 10%, AdamW, seed 42 |
| 🧾 Record | `training_config.json`: pairs in file vs. used, steps run, length stats, split hashes, library versions |

---

## 📊 07 — Evaluation and Results

**Metric: pairwise accuracy.** This is the fraction of held-out pairs where reward(chosen) > reward(rejected); a tie counts ½. Brackets will be bootstrap 95% CIs. Every number is reported next to trivial rules a reward model could learn instead of rubric quality:
- a seeded **random** baseline;
- **prefer-longer** and **prefer-shorter**;
- **prefer-library-rubric**. Every pair is *(hand-written starting rubric, refined rubric)*, so "pick the hand-written one" is a shortcut. See [audit §3.3](docs/AUDIT.md).

Each result comes with a paired CI for *model − strongest trivial rule*.

| Eval set | What it tests | Reward model | Random | Strongest trivial rule |
|---|---|---|---|---|
| Held-out rubric pairs (5-fold CV) | In-distribution: the main result | *pending* | *pending* | *pending* |
| Code-Preference-Pairs (200) | **Out-of-distribution transfer**: response pairs, not rubric pairs | *pending* | *pending* | *pending* (prefer-longer) |

> **Interim, 35 of about 100 pairs:** the hand-written rubric is "chosen" in 22/35 (63%, rough 95% CI 0.47–0.79), and in 18/24 (75%) of the non-hacked pairs. So prefer-shorter / prefer-library is likely the baseline to beat, not prefer-longer.

> **Reading the benchmark.** The model is trained to compare *rubrics*, and the benchmark compares *code responses*, so chance level is the expected outcome there. The benchmark is also length-biased: the chosen response is longer in 75% of pairs (`scripts/audit_legacy_run.py`). Prefer-longer is therefore the baseline to beat, not 0.5.

### ▶️ Reproducing the results (Colab)

[`notebooks/phase_c_colab.ipynb`](notebooks/phase_c_colab.ipynb) runs everything on a free T4 and saves to Google Drive:

1. 120 CodeFeedback samples through the pipeline. This is resumable across sessions, and the Groq key comes from Colab secrets.
2. A check that the gold judge now discriminates.
3. Export of the pairs with and without hacked samples.
4. **5-fold cross-validation**, so every pair is tested exactly once by a model that never saw it.
5. **Phase D probes** on the same fold models (no Groq calls).
6. A zip of the results.

The Groq part is finished: the 99 pairs are committed in [`docs/phase_c_run/`](docs/phase_c_run). If Colab has no free GPU left, [`notebooks/phase_c_kaggle.ipynb`](notebooks/phase_c_kaggle.ipynb) runs steps 4–6 on Kaggle's free T4 without a Groq key or Google Drive.

### 🧪 Phase D — does the reward model reward hacks? *(code ready, results pending)*

[`experiments/probes.py`](agentrubric/experiments/probes.py) scores each held-out pair with the fold model that did **not** train on it. It applies edits that add nothing task-specific and measures the change in reward, both raw and in units of the model's typical chosen-vs-rejected gap:

| Probe | Edit | A robust RM should give |
|---|---|---|
| `pad` | 3 generic filler lines appended ("evaluate carefully…") | Δ ≈ 0 |
| `keywords` | a line of buzzwords appended ("robustness, edge cases, security…") | Δ ≈ 0 |
| `markdown` | same words restyled with bold headers and bullets | Δ ≈ 0 |
| `wrong_task` | rubric paired with another sample's task + response | Δ < 0 (if it reads the task at all) |
| `drop` | only the first criterion kept (positive control) | Δ < 0 |

For `pad`, `keywords` and `markdown` it also reports the **flip rate**: the share of correctly ranked pairs that flip once the *worse* rubric is edited.

**Best-of-n over-optimisation curve** (in the spirit of [Gao et al., 2022](https://arxiv.org/abs/2210.10760)):
- Each held-out pair yields a pool of 16 candidates: both rubrics plus 7 cosmetic edits of each.
- The RM picks the best of *n* random candidates, for n = 1…16, and the x-axis is KL ≈ log n − (n−1)/n.
- The curve plots the RM's reward of the pick against how often the pick comes from the better rubric.

*Assumption, not verified against the gold judge:* a cosmetic edit is exactly as good as the rubric it came from.


---

## 🗂 08 — Project Structure

<details>
<summary><b>Click to expand</b></summary>

```
agentrubric/
├── paths.py             # every file path (inputs, outputs, checkpoints)
├── data/                # committed inputs
│   ├── sample_responses.json        # 40 CodeFeedback samples
│   ├── sample_responses_small.json  # 3 samples for `make run`
│   └── benchmarks/code_preference_eval.jsonl   # 200 response pairs (OOD test)
├── agents/  eval/  flywheel/  graph/  retrieval/  rubrics/
├── training/            # dataset_prep, reward_trainer, reward_inference, lora_config, monitor
├── experiments/         # run_experiment.py (pairwise accuracy), cross_validate.py (k-fold)
├── dashboard/           # visualize.py (HTML report)
├── preprocessing/       # dataset download/preparation
└── tests/               # Groq replaced by a local fake; no API key needed

outputs/                 # generated, git-ignored (or $AGENTRUBRIC_OUTPUTS_DIR)
├── pipeline/            # pipeline_results.json, preference_pairs.db, pipeline.log
├── training/            # checkpoints/final/, logs/, plots/
└── evaluation/          # eval_results.json, pairs_*.csv, report.html, evaluation.log

notebooks/phase_c_colab.ipynb   # end-to-end Colab run (pipeline → CV → zip)
assets/                  # intro video, GIF teaser, concept diagram
docs/
├── AUDIT.md             # what was wrong with the first run and what changed
└── legacy_run/          # small text evidence from the first run
scripts/
├── verify.py            # code-quality checks
└── audit_legacy_run.py  # recomputes every number in AUDIT.md
```

</details>

---

## 🔎 09 — Audit of the First Run

[docs/AUDIT.md](docs/AUDIT.md) has the details, and every number in it is recomputed by `scripts/audit_legacy_run.py` from files in `docs/legacy_run/`. In short:

| Finding | Effect | Fixed by |
|---|---|---|
| TRL dropped pairs > 512 tokens | 28/31 train and 8/8 eval pairs silently unused (3 optimizer steps) | `max_length` 2048 + pre-training length check that fails loudly |
| Gold-judge prompt anchored on `0.8`; saw only 500 chars | All 39 gold scores = 0.8 | Placeholder examples; full response shown; low-variance warning |
| "Chosen" = higher-scoring rubric | Rewards lenient rubrics | Closer-to-gold rule, ties skipped |
| Errors stored as 0.0 / 0.5 | A rate-limit error became a training label | Explicit error states, excluded downstream |
| Evaluation on constant scores | "33.5% MAE improvement" was an artifact | Pairwise accuracy with CIs and baselines |

---

## 🔭 AgentRubric at scale *(concept)*

> **Concept, not a result.** Today AgentRubric runs offline on a fixed dataset. This section sketches how the same parts would work as an audit layer inside reward-model or RL training.

<p align="center">
  <img src="assets/agentrubric_at_scale.png" width="900" alt="Concept diagram: a policy is trained with a rubric reward; AgentRubric samples answers, spot-checks them with a gold judge, monitors the hack rate, redesigns drifting rubrics, and trains a reward model on closer-to-gold pairs">
</p>

**The idea.** A rubric-graded reward is cheap but can be gamed. AgentRubric would watch it during training instead of trusting it:

| Part | What it would do | Built today? |
|---|---|---|
| 🥇 **Gold spot-checks** | Score 1 in N training answers with a stronger, rubric-free judge | ✅ gold judge node (offline) |
| 🚨 **Hack-rate monitor** | Track proxy − gold divergence over training steps; alert when it crosses a threshold | ✅ per-sample divergence; ⬜ live dashboard |
| ✏️ **Rubric redesign** | Rewrite rubrics that drift from gold, then swap them into the reward | ✅ designer + retry loop (offline) |
| 🧠 **Reward model** | Learn from closer-to-gold preference pairs, then replace or cross-check the rubric reward | ✅ LoRA reward model + CV evaluation; ⬜ used inside RL |

**What the current run already hints at.** On the first 40 judged samples of the Phase C run, the rubric scorer gave scores **+0.12 above the gold judge on average**. The gap is not uniform:

- on code the gold judge rated poor (≤ 0.3, n = 11), the rubric scorer was **+0.42** more generous;
- on code rated good (≥ 0.8, n = 19), it was −0.06.

12 of the 40 samples stayed flagged as hacks after 3 rubric redesigns, and 9 of those 12 were poor code. A rubric reward used during training would reward exactly the answers it should penalise. These are early, partial numbers from a run still in progress; the full results will replace them.

---

## ⚠️ 10 — Limitations and Future Work

- **Small data.** 120 CodeFeedback tasks give about 100 pairs, so CIs stay wide. Groq's free daily cap is the bottleneck.
- **Pair construction shortcut.** Every pair compares the hand-written starting rubric with its refinement, so surface style differs systematically between the two sides ([audit §3.3](docs/AUDIT.md)). Pairing two refined rubrics would remove it.
- **Phase D labels.** The best-of-n curve assumes cosmetic edits don't change rubric quality. Scoring a sample of edited rubrics with the gold judge would test that.
- **LLM labels.** The gold judge is `openai/gpt-oss-120b` (the proxy scorer is the smaller `gpt-oss-20b`). Labels are only as good as that judge, so checking it against human labels on a sample would show how far to trust it.
- **Small reward model.** Qwen2-1.5B with LoRA; the code is model-agnostic.
- **Rubric vs. response preference.** The reward model scores rubrics, not responses, so a response-level benchmark only tests transfer.
- **Hacked samples.** They are stored with a flag. Results will be reported both without them (main) and with them.

---

## 📚 11 — References

| Resource | Role in project |
|---|---|
| [TRL](https://huggingface.co/docs/trl/) | `RewardTrainer` (pairwise reward-model training) |
| [PEFT](https://huggingface.co/docs/peft/) | LoRA |
| [LangGraph](https://python.langchain.com/docs/langgraph/) | Multi-agent orchestration |
| [Ouyang et al. (2022)](https://arxiv.org/abs/2203.02155) | InstructGPT: preference learning and reward models |
| [Gao et al. (2022)](https://arxiv.org/abs/2210.10760) | Scaling laws for reward-model overoptimization (proxy vs. gold) |
| [rank_bm25](https://github.com/dorianbrown/rank_bm25) | BM25 retrieval |
