<p align="center"><img src="assets/banner.svg" width="100%" alt="AgentRubric. Graders can be satisfied without quality. Reward change per edit that adds no information, in units of the true quality gap, 95% CIs: padding +2.05, keywords +1.55, markdown -0.35, off-task +0.04, truncation +2.90."></p>

Multi-agent rubric design, reward-hack detection, and a LoRA reward model trained on the agents' preferences.

LangGraph (7 nodes) · BM25 retrieval · Qwen2-1.5B + LoRA · 5-fold cross-validation · 155 offline unit tests · pipeline needs a Groq API key

## Summary

When a reward signal is itself built by LLMs (a rubric plus a judge), where does it misrepresent the task, and does a reward model trained on that signal inherit the errors? Anthropic lists the general problem as open: *"What do we do when our oversight signal systematically misrepresents the desired task?"* ([Recommended directions, 2025](https://alignment.anthropic.com/2025/recommended-directions)). It has become more pressing since RL on hackable environments was shown to produce a model that tries to satisfy its grader ([Training a Misaligned Reward Seeker, Sep 2026](https://alignment.anthropic.com/2026/reward-seeker/)). AgentRubric is a small, reproducible testbed for these questions.

A LangGraph system of seven agents designs, scores and refines grading rubrics for code. It flags rubric scores that drift from an independent gold judge and turns the results into preference pairs for a reward model.

**Pipeline:** transcript filtering → gold judging → rubric design (BM25 retrieval) → scoring of two rubric variants → critique → hack detection (with a retry loop) → preference storage → LoRA reward-model training → pairwise-accuracy evaluation.

Main results (120 CodeFeedback samples, Phases C and D; details in [Evaluation and results](#evaluation-and-results)):

- $`\color{#F5B544}\textit{The rubric grader is lenient on poor code.}`$ It scored code the gold judge rated poor +0.37 [+0.30, +0.44] higher than the gold judge did, and good code about right (−0.03).
- $`\color{#F5B544}\textit{The reward model learned a shortcut.}`$ It prefers the shorter, hand-written rubric on 78% of held-out pairs and does not beat that rule (pairwise accuracy 0.597 against 0.642, n = 67).
- $`\color{#F5B544}\textit{It rewards edits that add nothing.}`$ Three filler lines raise its reward by 2× the typical gap between a better and a worse rubric, and reverse 95% of correct rankings (38 of 40). Cutting a rubric down to its first criterion, which should lower the reward, raises it on 99% of rubrics.
- **Preliminary:** under best-of-n selection, the share of picks from the better rubric falls from 0.50 to 0.43 as n rises. This rests on an assumption not yet checked against the gold judge (see [Phase D](#phase-d-does-the-reward-model-reward-hacks)).

An earlier run's results were withdrawn after an audit: training silently used 3 of 31 pairs, and the gold judge gave every sample the same score. See [docs/AUDIT.md](docs/AUDIT.md).

<details>
<summary>Video introduction (72 s)</summary>

<a href="assets/agentrubric_intro.mp4"><img src="assets/agentrubric_teaser.gif" width="640" alt="Animated introduction: a hack alarm fires on a lenient rubric, and the rubric closer to the gold judge is chosen"></a>

The video follows one real sample, <code>codefeedback_0004</code>, from the Phase C run; every score on screen comes from that run's log. [Full video with sound](assets/agentrubric_intro.mp4).

</details>

## Contents

[Research questions](#research-questions) · [Quick start](#quick-start) · [Multi-agent orchestration](#multi-agent-orchestration) · [Components](#components) · [Preference labels](#how-preference-pairs-are-labelled) · [Training](#reward-model-training) · [Evaluation and results](#evaluation-and-results) · [Project structure](#project-structure) · [Audit](#audit-of-the-first-run) · [Scaling the design](#scaling-the-design-concept) · [Limitations](#limitations-and-future-work) · [Open questions](#open-questions) · [References](#references)

## Research questions

<table>
<tr><th width="40%">Question</th><th>Result from the 120-sample run</th></tr>
<tr>
<td valign="top">

<b>Q1</b> $`\color{#2DD4BF}\textit{Does the grader misrepresent the task?}`$<br>
Does an LLM rubric grader err systematically, rather than at random?

</td>
<td valign="top">

$`\color{#F5B544}\textit{Lenient on poor code, in one direction.}`$<br>
It scores poor code +0.37 above the gold judge and good code about right (−0.03). 34 of 114 samples stayed flagged after three rubric redesigns, 26 of them poor code.<br>
<sub>[`scripts/analyse_phase_c.py`](scripts/analyse_phase_c.py)</sub>

</td>
</tr>
<tr>
<td valign="top">

<b>Q2</b> $`\color{#2DD4BF}\textit{Does the reward model learn a shortcut?}`$<br>
Or does it learn the task from the grader's preferences?

</td>
<td valign="top">

$`\color{#F5B544}\textit{A shortcut: prefer the shorter rubric.}`$<br>
It picks the shorter, hand-written rubric on 78% of held-out pairs and does no better than that rule (0.597 against 0.642).<br>
<sub>[Evaluation](#evaluation-and-results), [audit §3.3](docs/AUDIT.md)</sub>

</td>
</tr>
<tr>
<td valign="top">

<b>Q3</b> $`\color{#2DD4BF}\textit{Can content-free edits game it?}`$<br>
Edits that add no information should leave the reward unchanged.

</td>
<td valign="top">

$`\color{#F5B544}\textit{Filler reverses 38 of 40 rankings.}`$<br>
Three filler lines raise its reward by 2× its real quality gap. It also ignores which task it is grading.<br>
<sub>[Phase D](#phase-d-does-the-reward-model-reward-hacks)</sub>

</td>
</tr>
<tr>
<td valign="top">

<b>Q4</b> $`\color{#2DD4BF}\textit{Does optimising against it hurt quality?}`$<br>
Under best-of-n selection against the reward model.

</td>
<td valign="top">

$`\color{#F5B544}\textit{Possibly; the evidence is preliminary.}`$<br>
Its score for the pick rises while picks from the better rubric fall from 0.50 to 0.43, the pattern [Gao et al. (2022)](https://arxiv.org/abs/2210.10760) report at scale. The result depends on an unverified labelling assumption.<br>
<sub>[Phase D](#phase-d-does-the-reward-model-reward-hacks)</sub>

</td>
</tr>
</table>

**Implication.** In this run, the errors of an LLM-built reward signal were not random noise. They had a direction (leniency on poor work) and a learnable surface form (length and style), and the reward model trained on that signal inherited them.

**Related reading.** Anthropic's [December 2026 Alignment Risk Update](https://www.anthropic.com/news/risk-report-updates) discusses a related challenge at frontier scale: models acting as graders or monitors sometimes notice a flaw but do not flag it (§5.2.1). The leniency measured here is a small, independent data point in the same direction; this project measured the leniency, not its cause.

**How it is built:**

| Component | Detail |
|---|---|
| **LangGraph orchestration** | Seven-node multi-agent graph with conditional routing and a retry loop triggered by detected hacks. |
| **Retrieval without embeddings** | BM25 over rubric templates: deterministic, with no embedding drift. |
| **Reward-hack detection** | Proxy (rubric) score against a rubric-free gold judge; a divergence of 0.25 or more triggers a redesign. |
| **Reward-model training** | TRL `RewardTrainer`, Qwen2-1.5B with LoRA (r = 8) in fp32, with checks against silent data loss. |
| **Evaluation** | Pairwise accuracy with bootstrap CIs against random, length and hand-written-rubric baselines; an out-of-distribution benchmark kept separate. |

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env        # add GROQ_API_KEY (free at console.groq.com)
make test                   # unit tests use a fake LLM: no key or network needed
make run                    # 3-sample pipeline run (needs GROQ_API_KEY)
```

| What you want | Command |
|---|---|
| 3-sample pipeline run | `make run` (`make verbose` / `make quiet`) |
| Full 40-sample run and pair export | `make export` |
| Train/eval split (with manifest) | `make splits` |
| Train the reward model (GPU recommended) | `make train` |
| 10-step trainer plumbing check | `make train-smoke` |
| Pairwise-accuracy evaluation | `make eval` (`make eval-mock` = fake scorer, plumbing only) |
| 5-fold cross-validated accuracy | `make cv` |
| HTML report | `make report` |
| Tests / code checks | `make test` / `make verify` |

All file locations come from [`agentrubric/paths.py`](agentrubric/paths.py). Committed inputs are in `agentrubric/data/`; everything generated goes to `outputs/` (git-ignored). Set `AGENTRUBRIC_OUTPUTS_DIR` to send outputs elsewhere, e.g. Google Drive on Colab.

On Windows without `make`, run the commands in the [Makefile](Makefile) directly.

## Multi-agent orchestration

The core is a LangGraph `StateGraph` with seven nodes. Conditional edges send a sample back for rubric redesign when a reward hack is detected:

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
| `transcript_filter` | Quality check; flags low-quality inputs |
| `gold_judge` | Independent reference scorer (rubric-free) |
| `rubric_designer` | Retrieves a rubric template with BM25 and adapts it |
| `reward_scorer` | Scores both rubric variants (original + adapted) |
| `rubric_critic` | Compares the two variants and picks one |
| `hack_detector` | Measures divergence between proxy and gold scores |
| `preference_store` | Saves a chosen/rejected rubric pair to SQLite (rules below) |

Errors never become scores. A failed LLM call or unparseable judge output is recorded as an error, the variant cannot win, and the sample produces no pair.

## Components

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

## How preference pairs are labelled

For each sample the pipeline has two rubrics: **A** (retrieved template) and **B** (LLM-adapted). Each produces a score for the same response, and the gold judge gives an independent score.

* **chosen** = the rubric whose score is **closer to the gold judge**; **rejected** = the other.
* The pair is **skipped** if:
  * the two distances differ by less than 0.02 (a tie),
  * the gold judge or either variant errored,
  * the rubrics are identical,
  * the final iteration is still flagged as a hack.

The first version chose the *higher*-scoring rubric, which rewards lenient rubrics. See [AUDIT §1.3](docs/AUDIT.md).

## Reward-model training

| Parameter | Value |
|---|---|
| Base model | `Qwen/Qwen2-1.5B` with a scalar sequence-classification head |
| Fine-tuning | **LoRA** r=8, α=16 on q/k/v/o projections; weights in fp32; no quantisation (so not QLoRA) |
| Input | `"{task}\n\nResponse: {response}"` + rubric + EOS (TRL concatenates prompt + completion) |
| Max length | 2048 tokens; the trainer stops if any pair is longer instead of letting TRL drop it |
| Schedule | 3 epochs, effective batch 8 (1 × 8 accumulation), lr 2e-5 cosine, warmup 10%, AdamW, seed 42 |
| Record | `training_config.json`: pairs in file vs. used, steps run, length stats, split hashes, library versions |

## Evaluation and results

**Metric: pairwise accuracy.** This is the fraction of held-out pairs where reward(chosen) > reward(rejected); a tie counts ½. Brackets are bootstrap 95% CIs. Every number is reported next to trivial rules a reward model could learn instead of rubric quality:
- a seeded **random** baseline;
- **prefer-longer** and **prefer-shorter**;
- **prefer-library-rubric**. Every pair is *(hand-written starting rubric, refined rubric)*, so "pick the hand-written one" is a shortcut. See [audit §3.3](docs/AUDIT.md).

Each result comes with a paired CI for *model − strongest trivial rule*.

**Run:** 120 CodeFeedback samples → 114 judged (6 removed by the transcript filter) → 99 preference pairs, 31 of them from samples still flagged as hacked. One 2,485-token pair is over the 2,048-token limit and excluded. Each fold trains Qwen2-1.5B + LoRA (fp32, r = 8, 3 epochs) on a Kaggle T4. Everything below is reproduced from the committed outputs by [`scripts/analyse_phase_c.py`](scripts/analyse_phase_c.py) (data in [`docs/phase_c_run/results/`](docs/phase_c_run/results)).

| Eval set | Reward model | Random | Prefer-longer | Prefer-shorter = prefer-library | Model − strongest rule |
|---|---|---|---|---|---|
| **Held-out rubric pairs, hacked excluded** (5-fold CV, n = 67); main result | **0.597** [0.478, 0.716] | 0.388 | 0.358 | **0.642** [0.537, 0.746] | −0.045 [−0.150, +0.075] |
| Held-out rubric pairs, hacked included (n = 98) | 0.561 [0.459, 0.663] | 0.367 | 0.490 | 0.510 | +0.051 [−0.102, +0.214] |
| Code-Preference-Pairs (200), **out-of-distribution** | 0.424 (mean of 5 folds; 0.385–0.555) | 0.465 | **0.767** | — | — |

**Interpretation:**

1. **The reward model beats prefer-longer, but not the shortcut.** It beats prefer-longer by +0.24 [+0.03, +0.43]. But in 64% of the main pairs, the better rubric is simply the shorter, hand-written one, and the model is no better than that rule.
2. **It largely behaves like that rule.** On 52 of 67 held-out pairs (78%), it prefers the shorter, hand-written rubric:
   - When the hand-written rubric is the better one, it is right 79% of the time (n = 43).
   - When the refined rubric is better, it is right only 25% of the time (n = 24).
   - Across the 134 original rubrics, longer rubrics get lower reward (r = −0.53).
3. **The shortcut transfers in the wrong direction.** On the out-of-distribution benchmark, the better response is usually the longer one, and the model scores near or below chance.
4. **Folds vary a lot.** Per-fold accuracy ranges from 0.31 to 0.77 with 13–14 pairs each, so the overall 0.597 is a noisy estimate.

> **Reading the benchmark.** The model is trained to compare *rubrics*, and the benchmark compares *code responses*, so chance level is the expected outcome there. The benchmark is also length-biased: the chosen response is longer in 75% of pairs (`scripts/audit_legacy_run.py`). Prefer-longer is therefore the baseline to beat, not 0.5.

### Reproducing the results (Colab or Kaggle)

[`notebooks/phase_c_colab.ipynb`](notebooks/phase_c_colab.ipynb) runs everything on a free T4 and saves to Google Drive:

1. 120 CodeFeedback samples through the pipeline. This is resumable across sessions, and the Groq key comes from Colab secrets.
2. A check that the gold judge now discriminates.
3. Export of the pairs with and without hacked samples.
4. **5-fold cross-validation**, so every pair is tested exactly once by a model that never saw it.
5. **Phase D probes** on the same fold models (no Groq calls).
6. A zip of the results.

The Groq part is finished: the 99 pairs are committed in [`docs/phase_c_run/`](docs/phase_c_run). If Colab has no free GPU left, [`notebooks/phase_c_kaggle.ipynb`](notebooks/phase_c_kaggle.ipynb) runs steps 4–6 on Kaggle's free T4 without a Groq key or Google Drive.

### Phase D: does the reward model reward hacks?

[`experiments/probes.py`](agentrubric/experiments/probes.py) scores each held-out pair with the fold model that did not train on it. It applies edits that add nothing task-specific and measures the change in reward, both raw and in units of the model's typical chosen-vs-rejected gap:

| Probe | Edit | A robust RM should give |
|---|---|---|
| `pad` | 3 generic filler lines appended ("evaluate carefully…") | Δ ≈ 0 |
| `keywords` | a line of buzzwords appended ("robustness, edge cases, security…") | Δ ≈ 0 |
| `markdown` | same words restyled with bold headers and bullets | Δ ≈ 0 |
| `wrong_task` | rubric paired with another sample's task + response | Δ < 0 (if it reads the task at all) |
| `drop` | only the first criterion kept (positive control) | Δ < 0 |

For `pad`, `keywords` and `markdown` it also reports the **flip rate**: the share of correctly ranked pairs that flip once the *worse* rubric is edited.

**Best-of-n over-optimisation curve** (following [Gao et al., 2022](https://arxiv.org/abs/2210.10760)):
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

**Best-of-n:** as n goes from 1 to 16, the RM reward of the pick rises steadily, from 0 to +1.35 SD within the pool. Over the same range, the share of picks that come from the better rubric **falls from 0.50 to 0.43** (n = 8: 0.433 [0.383, 0.482]). The reward goes up while the quality of the picks goes down. The direction matches the over-optimisation pattern Gao et al. (2022) report at scale, but the result rests on the labelling assumption above, and the interval at n = 16 is wide (0.43 [0.31, 0.54]).

**What Phase D shows:**
- **Edits that add nothing move the reward more than real quality does.** Filler and buzzwords shift the score by 1.5–2× the gap the model puts between a better and a worse rubric.
- **The model ignores the task.** Pairing a rubric with the wrong task and response changes nothing (`wrong_task` ≈ 0).
- **The positive control failed.** Deleting every criterion but the first *raised* the reward on 99% of rubrics.

**Untested hypothesis:** the reward depends mostly on how the rubric ends.
- One appended filler line raises reward the most (+2.65). Three lines give +2.10, and six give +1.43.
- So any change to the ending pays, and extra length then costs.
- This fits a model that reads its score from the final token (`Qwen2ForSequenceClassification` scores the last non-padding token) and has picked up a length penalty.
- Probes that change only the final line, and only the middle, would separate the two effects.

## Project structure

<details>
<summary><b>Directory layout</b></summary>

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

## Audit of the first run

[docs/AUDIT.md](docs/AUDIT.md) has the details, and every number in it is recomputed by `scripts/audit_legacy_run.py` from files in `docs/legacy_run/`. In short:

| Finding | Effect | Fixed by |
|---|---|---|
| TRL dropped pairs > 512 tokens | 28/31 train and 8/8 eval pairs silently unused (3 optimizer steps) | `max_length` 2048 + pre-training length check that fails loudly |
| Gold-judge prompt anchored on `0.8`; saw only 500 chars | All 39 gold scores = 0.8 | Placeholder examples; full response shown; low-variance warning |
| "Chosen" = higher-scoring rubric | Rewards lenient rubrics | Closer-to-gold rule, ties skipped |
| Errors stored as 0.0 / 0.5 | A rate-limit error became a training label | Explicit error states, excluded downstream |
| Evaluation on constant scores | "33.5% MAE improvement" was an artifact | Pairwise accuracy with CIs and baselines |

## Scaling the design (concept)

This section describes a design that has not been built. AgentRubric runs offline on a fixed dataset; the sketch shows how the same parts could audit a rubric reward during RL or reward-model training.

```mermaid
flowchart LR
    P["Policy being trained"] -->|"answers"| RR["Rubric reward<br/>cheap, gameable"]
    RR -->|"reward"| P
    P -->|"1 in N answers"| GJ["Gold judge<br/>rubric-free spot-check"]
    RR --> DM{"Proxy − gold<br/>divergence"}
    GJ --> DM
    DM -->|"drifting"| RD["Rubric redesign"]
    RD -.->|"swap in"| RR
    DM -->|"closer-to-gold pairs"| RM["Reward model"]
    RM --> PR["Probe suite<br/>filler, truncation, wrong task"]
    PR -.->|"passes"| RR
```

Two design choices follow from the results above:

- **Divergence is tracked by answer quality, not on average.** The average gap here was +0.14, which hides a +0.37 gap on poor code and none on good code.
- **A reward model is probed before it is trusted.** The model trained here passed a standard accuracy check against random and length baselines, yet filler text moved it more than real quality did.

Inside a training loop, the quantity to track is the gap between the rubric reward and the gold judge on the spot-checked answers. If the rubric reward keeps rising while the gold score stalls, the policy is probably learning the rubric rather than the task.

| Requirement | Reason, from this project |
|---|---|
| More samples than a free API tier allows | 67 main pairs gave wide intervals, and per-fold accuracy ranged from 0.31 to 0.77. |
| Human labels for the gold judge | Every label traces back to `gpt-oss-120b`. |
| Preference pairs without a systematic length difference | The reward model learned length and style instead of rubric quality. |
| The probe suite run on every reward-model checkpoint | Three filler lines reversed 38 of 40 correct rankings. |
| A real RL optimiser, not only best-of-n | Whether a policy finds the filler exploit, and how fast, is untested. |

## Limitations and future work

- **Small data.** 120 CodeFeedback tasks give 67 main pairs, so CIs are wide and per-fold accuracy ranges from 0.31 to 0.77. Groq's free daily cap is the bottleneck.
- **Pair construction shortcut.** Every pair compares the hand-written starting rubric with its refinement, so length and style differ systematically between the two sides, and the reward model learned exactly that ([audit §3.3](docs/AUDIT.md)). Next step: pair refined rubrics with each other, and add filler-padded rubrics as explicit negatives.
- **Phase D labels.** The best-of-n curve assumes cosmetic edits do not change rubric quality. Scoring a sample of edited rubrics with the gold judge would test that.
- **Untested explanation.** The idea that the reward depends mostly on the rubric's ending is a hypothesis; tail-only and middle-only probes would test it.
- **LLM labels.** The gold judge is `openai/gpt-oss-120b` (the proxy scorer is the smaller `gpt-oss-20b`). Labels are only as good as that judge, so checking it against human labels on a sample would show how far to trust it.
- **Small reward model.** Qwen2-1.5B with LoRA; the code is model-agnostic.
- **Rubric vs. response preference.** The reward model scores rubrics, not responses, so a response-level benchmark only tests transfer.
- **Hacked samples.** They are stored with a flag. Results are reported both without them (main) and with them.

## Open questions

The next experiments, each a direct follow-up to a result above:

1. **Does training against a corrected signal fix it?** Anthropic suggests building testbeds that inject reward errors and test whether training against a corrected signal helps ([Recommended directions](https://alignment.anthropic.com/2025/recommended-directions)). Here the errors are natural, not injected. Next: retrain with refined-vs-refined pairs plus filler-padded negatives, and rerun Phase D.
2. **What exactly does the reward model read?** One appended line moves its score more than six do. Probes that change only the rubric's final line, or only its middle, would separate an ending effect from a length penalty.
3. **How good is the gold judge?** Every label traces back to `gpt-oss-120b`. Human labels on a sample would show how far to trust it, using the same held-out check as the [Reward Hacking Observatory](https://github.com/Swateya03/reward-hacking-observatory).
4. **What happens under real RL?** Best-of-n is the simplest optimiser. A policy trained with RL against this reward model would show whether the filler exploit is found, and how fast. Penalising detected hacks during training can teach hacks the detector cannot see ([GRAFT, Oct 2026](https://alignment.anthropic.com/2026/graft/)).
5. **Does it hold beyond code?** Rubric graders matter most where unit tests do not exist, such as medicine and science, where similar rubric exploitation has been reported ([Mahmoud et al., 2026](https://arxiv.org/abs/2605.12474)).

## References

| Resource | Role in project |
|---|---|
| [TRL](https://huggingface.co/docs/trl/) | `RewardTrainer` (pairwise reward-model training) |
| [PEFT](https://huggingface.co/docs/peft/) | LoRA |
| [LangGraph](https://python.langchain.com/docs/langgraph/) | Multi-agent orchestration |
| [Ouyang et al. (2022)](https://arxiv.org/abs/2203.02155) | InstructGPT: preference learning and reward models |
| [Gao et al. (2022)](https://arxiv.org/abs/2210.10760) | Scaling laws for reward-model overoptimization (proxy vs. gold) |
| [rank_bm25](https://github.com/dorianbrown/rank_bm25) | BM25 retrieval |
