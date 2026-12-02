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

**The question:** when the reward signal is itself built by LLMs (a rubric plus a judge), where does it systematically misrepresent the task, and does a reward model trained on that signal inherit the errors? Anthropic lists this as an open problem: *"What do we do when our oversight signal systematically misrepresents the desired task?"* ([Recommended directions, 2025](https://alignment.anthropic.com/2025/recommended-directions)). AgentRubric is a small, fully reproducible testbed for it. The question has sharpened since: Anthropic found that RL on hackable environments produces a model that tries to satisfy its grader ([Training a Misaligned Reward Seeker, Sep 2026](https://alignment.anthropic.com/2026/reward-seeker/)), which makes it urgent to know how easily a grader can be satisfied without real quality. Phase D measures exactly that.

A LangGraph multi-agent system designs, scores and iterates on reward rubrics for LLM outputs. It flags rubric scores that drift from an independent gold judge (a reward-hacking signal) and turns the result into preference pairs for training a reward model.

**Pipeline:** transcript filtering → gold judging → rubric design (BM25 retrieval) → dual-variant scoring → critique → hack detection (with retry loop) → preference storage → LoRA reward-model training → pairwise-accuracy evaluation.

> **📌 Result (Phase C + D, 120 samples).** The reward model learned a **shortcut, not rubric quality**. It agrees with "pick the shorter, hand-written rubric" on 78% of held-out pairs and does no better than that rule. It is also **easy to game**: appending three generic filler lines raises its reward by 2× the typical gap between a better and a worse rubric, and flips 95% of correctly ranked pairs. Under best-of-n selection, the share of good picks *falls* as optimisation pressure rises. Details are in [§07](#-07--evaluation-and-results).
>
> An earlier run's results were withdrawn after an audit (training silently used 3 of 31 pairs, and the gold judge gave every sample the same score); see **[docs/AUDIT.md](docs/AUDIT.md)**.

---

## 📑 Table of Contents

| Overview | Pipeline | Training & Evaluation | Project |
|---|---|---|---|
| [Research questions](#-01--research-questions) | [Multi-agent graph](#-03--multi-agent-orchestration) | [Preference labels](#-05--how-preference-pairs-are-labelled) | [Project structure](#-08--project-structure) |
| [Quick start & commands](#-02--quick-start--commands) | [Components](#-04--project-components) | [Reward model training](#-06--reward-model-training) | [Audit](#-09--audit-of-the-first-run) |
| [AgentRubric at scale *(concept)*](#-agentrubric-at-scale-concept) | | [Evaluation & results](#-07--evaluation-and-results) | [Limitations](#-10--limitations-and-future-work) · [Open questions](#-open-research-questions) · [References](#-11--references) |

---

## 🏗 01 — Research questions

| # | Question | Answer from the 120-sample run | Where |
|---|---|---|---|
| **Q1** | **Does an LLM rubric grader systematically misrepresent the task?** | Yes, and in one direction. It scores **poor code +0.37 above the gold judge**, and good code about right (−0.03). 34 of 114 samples stayed flagged after 3 rubric redesigns, 26 of them poor code | [§ at scale](#-agentrubric-at-scale-concept) |
| **Q2** | **Does a reward model trained on that signal learn the task, or a shortcut?** | A shortcut. It picks the shorter, hand-written rubric on **78%** of held-out pairs and does no better than that rule (0.597 vs 0.642) | [§07](#-07--evaluation-and-results), [audit §3.3](docs/AUDIT.md) |
| **Q3** | **Can it be gamed by edits that add nothing?** | Yes. Three filler lines raise its reward by **2×** its real quality gap and flip **95%** of correct rankings. It also ignores which task it is grading | [Phase D](#-phase-d--does-the-reward-model-reward-hacks-yes) |
| **Q4** | **Does optimising against it make outcomes worse?** | Yes, in miniature. Under best-of-n, its score for the pick keeps rising while good picks fall from **0.50 to 0.43**, the pattern [Gao et al. (2022)](https://arxiv.org/abs/2210.10760) measure at scale | [Phase D](#-phase-d--does-the-reward-model-reward-hacks-yes) |

**Takeaway:** errors in an LLM-built reward signal are not random noise. They have a direction (leniency on poor work), a learnable surface form (length and style), and they compound when a reward model is trained on them and then optimised against.

**How it is built:**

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

**Metric: pairwise accuracy.** This is the fraction of held-out pairs where reward(chosen) > reward(rejected); a tie counts ½. Brackets are bootstrap 95% CIs. Every number is reported next to trivial rules a reward model could learn instead of rubric quality:
- a seeded **random** baseline;
- **prefer-longer** and **prefer-shorter**;
- **prefer-library-rubric**. Every pair is *(hand-written starting rubric, refined rubric)*, so "pick the hand-written one" is a shortcut. See [audit §3.3](docs/AUDIT.md).

Each result comes with a paired CI for *model − strongest trivial rule*.

**Run:** 120 CodeFeedback samples → 114 judged (6 removed by the transcript filter) → 99 preference pairs, 31 of them from samples still flagged as hacked. One 2,485-token pair is over the 2,048-token limit and excluded. Each fold trains Qwen2-1.5B + LoRA (fp32, r = 8, 3 epochs) on a Kaggle T4. Everything below is reproduced from the committed outputs by [`scripts/analyse_phase_c.py`](scripts/analyse_phase_c.py) (data in [`docs/phase_c_run/results/`](docs/phase_c_run/results)).

| Eval set | Reward model | Random | Prefer-longer | Prefer-shorter = prefer-library | Model − strongest rule |
|---|---|---|---|---|---|
| **Held-out rubric pairs, hacked excluded** (5-fold CV, n = 67) — *main result* | **0.597** [0.478, 0.716] | 0.388 | 0.358 | **0.642** [0.537, 0.746] | −0.045 [−0.150, +0.075] |
| Held-out rubric pairs, hacked included (n = 98) | 0.561 [0.459, 0.663] | 0.367 | 0.490 | 0.510 | +0.051 [−0.102, +0.214] |
| Code-Preference-Pairs (200), **out-of-distribution** | 0.424 (mean of 5 folds; 0.385–0.555) | 0.465 | **0.767** | — | — |

**What the numbers say:**

1. **The reward model beats prefer-longer, but not the shortcut.** It beats prefer-longer by +0.24 [+0.03, +0.43]. But in 64% of the main pairs, the better rubric is simply the shorter, hand-written one, and the model is no better than that rule.
2. **It mostly *is* that rule.** On 52 of 67 held-out pairs (78%), it prefers the shorter, hand-written rubric:
   - When the hand-written rubric is the better one, it is right 79% of the time (n = 43).
   - When the refined rubric is better, it is right only 25% of the time (n = 24).
   - Across the 134 original rubrics, longer rubrics get lower reward (r = −0.53).
3. **The shortcut transfers in the wrong direction.** On the out-of-distribution benchmark, the better response is usually the longer one, and the model scores near or below chance.
4. **Folds vary a lot.** Per-fold accuracy ranges from 0.31 to 0.77 with 13–14 pairs each, so the overall 0.597 is a noisy estimate.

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

### 🧪 Phase D — does the reward model reward hacks? **Yes.**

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

**Results** (67 held-out pairs; each pair is scored only by the fold model that never trained on it; mean pair gap |r_chosen − r_rejected| = 1.03):

| Probe | Δ reward [95% CI] | In pair gaps | Reward went up | Flip rate | A robust RM |
|---|---|---|---|---|---|
| `pad` (3 filler lines) | **+2.10** [+1.87, +2.34] | **+2.0×** | 96% | **0.95** (38 of 40) | ≈ 0 |
| `keywords` (buzzword line) | **+1.59** [+1.40, +1.78] | +1.5× | 92% | **0.82** (33 of 40) | ≈ 0 |
| `markdown` (same words) | −0.36 [−0.49, −0.22] | −0.3× | 19% | 0.05 | ≈ 0 |
| `wrong_task` | +0.04 [−0.05, +0.13] | +0.04× | 51% | — | < 0 |
| `drop` (keep 1st criterion only) | **+2.97** [+2.76, +3.19] | +2.9× | 99% | — | < 0 (control) |

<p align="center">
  <img src="assets/phase_d_overoptimisation.png" width="640" alt="Best-of-n curve: as n grows from 1 to 16, the reward model's score of the pick rises from 0 to 1.35 standard deviations while the share of picks from the better rubric falls from 0.50 to 0.43, below the clean pairwise accuracy of 0.60">
</p>

**Best-of-n:** as n goes from 1 to 16, the RM reward of the pick rises steadily, from 0 to +1.35 SD within the pool. Over the same range, the share of picks that come from the better rubric **falls from 0.50 to 0.43** (n = 8: 0.433 [0.383, 0.482]). The reward goes up while the quality of the picks goes down. This is the Goodhart pattern that Gao et al. (2022) measure at scale, here on a small rubric reward model.

**What Phase D shows:**
- **Edits that add nothing move the reward more than real quality does.** Filler and buzzwords shift the score by 1.5–2× the gap the model puts between a better and a worse rubric.
- **The model ignores the task.** Pairing a rubric with the wrong task and response changes nothing (`wrong_task` ≈ 0).
- **The positive control failed.** Deleting every criterion but the first *raised* the reward on 99% of rubrics.

**A hypothesis, not yet tested:** the reward depends mostly on how the rubric *ends*.
- One appended filler line raises reward the most (+2.65). Three lines give +2.10, and six give +1.43.
- So *any* change to the ending pays, and extra length then costs.
- This fits a model that reads its score from the final token (`Qwen2ForSequenceClassification` scores the last non-padding token) and has picked up a length penalty.
- Probes that change only the final line, and only the middle, would separate the two effects.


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

**What the Phase C run shows.** Across the 114 judged samples, the rubric scorer gave scores **+0.14 [+0.10, +0.19] above the gold judge** on average. The gap is not uniform:

- on code the gold judge rated poor (≤ 0.3, n = 38), the rubric scorer was **+0.37 [+0.30, +0.44]** more generous;
- on code rated good (≥ 0.8, n = 51), it was −0.03 [−0.07, +0.01].

34 samples stayed flagged as hacks after 3 rubric redesigns, and 26 of those 34 were poor code. A rubric reward used during training would reward exactly the answers it should penalise. The reward model trained on the pairs adds its own problem: Phase D shows it can be gamed by filler text.

---

## ⚠️ 10 — Limitations and Future Work

- **Small data.** 120 CodeFeedback tasks give 67 main pairs, so CIs are wide and per-fold accuracy ranges from 0.31 to 0.77. Groq's free daily cap is the bottleneck.
- **Pair construction shortcut.** Every pair compares the hand-written starting rubric with its refinement, so length and style differ systematically between the two sides, and the reward model learned exactly that ([audit §3.3](docs/AUDIT.md)). Next step: pair refined rubrics with each other, and add filler-padded rubrics as explicit negatives.
- **Phase D labels.** The best-of-n curve assumes cosmetic edits don't change rubric quality. Scoring a sample of edited rubrics with the gold judge would test that.
- **Untested explanation.** The idea that the reward depends mostly on the rubric's ending is a hypothesis; tail-only and middle-only probes would test it.
- **LLM labels.** The gold judge is `openai/gpt-oss-120b` (the proxy scorer is the smaller `gpt-oss-20b`). Labels are only as good as that judge, so checking it against human labels on a sample would show how far to trust it.
- **Small reward model.** Qwen2-1.5B with LoRA; the code is model-agnostic.
- **Rubric vs. response preference.** The reward model scores rubrics, not responses, so a response-level benchmark only tests transfer.
- **Hacked samples.** They are stored with a flag. Results are reported both without them (main) and with them.

---

## ❓ Open research questions

The next experiments, each one a direct follow-up to a result above:

1. **Does training against a corrected signal fix it?** Anthropic suggests building testbeds that inject reward errors and test whether training against a corrected signal helps ([Recommended directions](https://alignment.anthropic.com/2025/recommended-directions)). Here the errors are natural, not injected. Next: retrain with refined-vs-refined pairs plus filler-padded negatives, and rerun Phase D.
2. **What exactly does the reward model read?** One appended line moves its score more than six do. Probes that change only the rubric's final line, or only its middle, would separate an ending effect from a length penalty.
3. **How good is the gold judge?** Every label traces back to `gpt-oss-120b`. Human labels on a sample would show how far to trust it, using the same held-out check as the [Reward Hacking Observatory](https://github.com/Swateya03/reward-hacking-observatory).
4. **What happens under real RL?** Best-of-n is the simplest optimiser. A policy trained with RL against this reward model would show whether the filler exploit is found, and how fast. Penalising detected hacks during training can teach hacks the detector cannot see ([GRAFT, Oct 2026](https://alignment.anthropic.com/2026/graft/)).
5. **Does it hold beyond code?** Rubric graders matter most where unit tests do not exist, such as medicine and science, where similar rubric exploitation has been reported ([Mahmoud et al., 2026](https://arxiv.org/abs/2605.12474)).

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
