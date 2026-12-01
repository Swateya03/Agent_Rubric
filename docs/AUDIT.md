# AgentRubric audit (branch `fix/paths-and-eval`)

This file lists what was wrong with the first end-to-end run and what this
branch changes. The first run is the one whose outputs used to be committed
under `outputs/`, now kept as evidence in [`docs/legacy_run/`](legacy_run/).

Every number below about the legacy run is recomputed from those committed files by

```bash
python scripts/audit_legacy_run.py            # pipeline, pairs, training, eval
python scripts/audit_legacy_run.py --tokens   # + token counts (downloads the Qwen2-1.5B tokenizer)
```

**Bottom line.** The legacy run does not support any claim about reward-model
quality. Its headline results ("33.5% MAE improvement", "66.67% accuracy",
"0% hacks", "100% win-rate on 200 pairs") are withdrawn. Real results will come
from a fresh run with the fixed code (pending).

---

## 1. Findings

### 1.1 Training used 3 of 31 pairs (silent data loss) — critical

TRL's `RewardTrainer` drops every pair longer than `max_length` (it does this
in both trl 1.4.0, the pinned version, and 1.19). The repo set `max_length=512`.
Each training text is `prompt (task + code response) + rubric`, which is mostly
longer than that.

| | count |
|---|---|
| train pairs in `train.jsonl` | 31 |
| train pairs over 512 tokens (dropped) | 28 |
| eval pairs in `eval.jsonl` | 8 |
| eval pairs over 512 tokens (dropped) | 8 |
| optimizer steps run (`trainer_state.json`) | 3 |

The training log confirms both the filtering (`Filtering train >512 tokens`) and
that training ran on CPU (`no accelerator is found`). The reported "66.67%
accuracy" is the training-batch accuracy on those 3 pairs, i.e. 2 of 3.

**Fix.** `max_length` defaults to 2048. The trainer tokenizes every pair the way
TRL will (`prompt + completion + EOS`) *before* training, and stops with an error
if any pair would be dropped (`--allow-truncation-drop` to accept it explicitly).
`training_config.json` records pairs in file vs pairs actually used.

### 1.2 The gold judge gave every sample the same score — critical

All 39 gold scores were exactly **0.8**. There were two causes:

* **Anchoring.** The prompt's example output was literally
  `{"gold_score": 0.8, ...}`, and Llama-3.1-8B copied it. The rubric scorer's prompt
  had the same problem (`"score": 0.8` in its example JSON).
* **Truncation.** The gold judge saw only the first 500 characters of the
  response and 300 of the task. 32 of 40 responses and 29 of 40 tasks are
  longer than that, so the judge usually could not see the code it was grading.

A constant gold score means proxy/gold divergence measured only how far the
rubric score was from 0.8. It cannot tell good responses from bad ones.

**Fix.** Placeholders (`<number from 0.0 to 1.0>`) replace the numeric examples
in both prompts. The gold judge sees up to 2000 / 6000 characters of task /
response. `run_pipeline` warns when gold scores have std < 0.02.

### 1.3 "Chosen" rewarded lenient rubrics — design flaw

For each sample, the rubric that produced the **higher** score was saved as
`chosen`. A lenient rubric always scores higher, so this teaches a reward model
to prefer lenient rubrics, the opposite of hack resistance.

**Fix (agreed).** `chosen` is now the rubric whose score is **closer to the gold
judge**. Pairs are skipped when:

* the two distances differ by less than `MIN_PREFERENCE_MARGIN` (0.02), i.e. a tie,
* the gold judge failed,
* a variant failed to score,
* the rubric texts are identical,
* the final iteration is still flagged as a hack.

Each row records `label_rule`, and export ignores rows written under the old rule.

### 1.4 Most legacy pairs had no preference signal

Of the 39 saved pairs, 2 are invalid (§1.5). That leaves 37. Of those 37:

| | count |
|---|---|
| ties (both rubrics got the identical score; label was "A" by default) | 21 |
| pairs with a real score difference | 16 |
| of those, labels the closer-to-gold rule would flip | 3 (`0003`, `0006`, `0030`) |

Given §1.2 and §1.4, the legacy pairs are kept as evidence only and are **not**
used for training. They are not relabelled: with a constant gold score, the
closer-to-gold rule would only mean "closer to 0.8".

### 1.5 Errors were stored as real scores

* `score_response` turned any exception into an overall score of **0.0**.
  `codefeedback_0014` hit a Groq 429 rate limit, and its variant A was saved as
  a real 0.0 in a training pair.
* `parse_gold_output` returned **0.5** on unparseable output, so a fake but
  plausible judgement entered the data.
* `hack_detector` treated a missing gold score as 0.0.
* `codefeedback_0033` was still flagged as a hack after 3 retries, but its pair
  was saved anyway.

**Fix.** Errors are explicit:

* `RubricResult.error` is set on failure.
* The gold judge returns `None` plus `gold_error`.
* Errored variants cannot win and are excluded from divergence and from pairs.
* Results JSON writes `null`, never 0.0.
* The scorer also flags responses where the LLM omitted a criterion, since those
  previously under-weighted the score silently.

The new rules skip `0014` (error) and `0033` (hack) automatically; neither
needs special-casing.

### 1.6 The legacy evaluation measured nothing

On 8 eval rows, all three score lists were constant:

| | values |
|---|---|
| model score | 0.9994 on all 8 |
| baseline score | 0.5 on all 8 (error fallback) |
| gold score | 0.8 on all 8 |

So "MAE 0.1994 vs 0.3000" is just |0.9994 − 0.8| vs |0.5 − 0.8|. The script
also:

* read `task`/`response` keys that the eval rows don't have (they have
  `prompt`/`chosen`/`rejected`),
* loaded rubrics from a non-existent folder,
* fell back silently to a mock model when the checkpoint was missing,
* keyed its gold cache on Python's per-process-randomised `hash()`.

**Fix.** `experiments/run_experiment.py` is rewritten as a **pairwise-accuracy**
evaluation, which matches how the model was trained. It reports the fraction of
pairs where reward(chosen) > reward(rejected) (a tie counts ½) with bootstrap
95% CIs, compared with:

* a seeded random baseline,
* a prefer-longer baseline,
* a paired CI for model − prefer-longer.

The script scores text exactly as TRL trained it. It fails hard on a missing
checkpoint, and `--mock` is explicit, banner-labelled, and writes `mock_`-prefixed
files. Gold scores are no longer needed at eval time, so the gold cache is gone.

### 1.7 The 200-pair benchmark is a different task (out-of-distribution)

The reward model is trained on **rubric** pairs ("which rubric is better for this
task + response"). `code_preference_eval.jsonl` holds **response** pairs
(correct vs buggy code) under one generic system prompt: there is 1 distinct
prompt across 200 rows, and the coding task itself is absent.

**Decision (agreed).** The main result is accuracy on held-out rubric pairs.
The benchmark is reported separately, labelled as an out-of-distribution
transfer test, where chance level is the expected outcome.

The benchmark is also **length-biased**: the chosen response is longer in 75% of
pairs, so prefer-longer is a strong baseline there. Any benchmark number has to
be read against that baseline, not against 0.5.

### 1.8 Paths, outputs and hygiene

* **Paths.** Modules wrote to four different roots: `data/` at the repo root
  (not committed, so `make run` failed on a fresh clone), `outputs/`, and
  CWD-relative `results/` and `checkpoints/`. Now `agentrubric/paths.py` is the
  only place paths are defined, and `tests/test_paths.py` fails if any module
  uses `__file__` or a bare relative path. Set `AGENTRUBRIC_OUTPUTS_DIR` to
  redirect all generated files, for example to Google Drive on Colab.
* **Committed outputs.** About 60 MB of generated files had been committed, including
  `optimizer.pt`, adapter weights, two copies of the tokenizer, duplicated
  datasets, and two copies of the SQLite DB. They are untracked now; `outputs/`
  is git-ignored.
* **Logs.** The UTF-16 logs (from PowerShell redirection) are converted to
  UTF-8. New logs are written by a UTF-8 `FileHandler`.
* **Stale splits.** `dataset_prep` writes `split_manifest.json`, which holds the
  sha256 of the source export and of each split plus the sample ids. The trainer
  refuses splits that no longer match the export.
* **Re-runs.** The preference DB persists across runs. Export keeps the newest
  pair per sample, and `run_pipeline --reset-db` starts clean. `run_pipeline`
  refuses to start without a `GROQ_API_KEY`, because otherwise every call fails
  and produces no data.
* **Other fixes:**
  * `make run` uses a committed 3-sample input.
  * The `.gitignore` comment claiming `data/sample_responses.json` was committed
    is gone.
  * The `model_loader` `__main__` import is fixed.
  * Tests no longer write into the repo; Groq is replaced by a local fake, so
    the suite passes with no API key.
  * Stale test assertions are updated (6 rubric files; the coding query now
    retrieves `code_quality`).

### 1.9 Wording corrections

* **QLoRA vs LoRA.** "QLoRA" is wrong: `load_in_4bit` was never used. The model
  is LoRA on fp32 weights.
* **Base model.** The base model is `Qwen/Qwen2-1.5B`, not `-Instruct`.
* **Hardware.** The legacy training ran on CPU, not on the RTX 3050.
* **Pipeline stats.** "0% hacks / 0% flagged / 100% pass" is wrong: 1 sample
  flagged (`0011`), 1 sample hacked (`0033`), 38 of 40 passed.

---

## 2. Verified on this branch (no API calls, no real training)

* **Test suite.** 129 tests pass with no `GROQ_API_KEY` (the baseline on `main`
  was 9 failed, 76 passed). New tests cover:
  * path rules,
  * closer-to-gold labelling and every skip rule,
  * error states,
  * pairwise accuracy and CIs on fake oracle, anti-oracle and constant models,
  * stale-split and over-length guards,
  * a fake-LLM end-to-end run: pipeline → DB → export → split → eval.
* `python scripts/verify.py`: all checks pass.
* **Trainer plumbing.** The trainer was checked against the pinned versions
  (transformers 5.9.0, trl 1.4.0, peft 0.19.1) using a tiny random Qwen2 model
  built locally:
  * With `--max-length 512` on legacy pairs it stops with "10 pairs exceed
    max_length".
  * With 2048 it runs 10 steps and writes `training_config.json`,
    `trainer_state.json` and a UTF-8 log.
  * The eval script then loads that checkpoint and writes results and the HTML
    report.
  * All of these numbers come from a random tiny model and mean nothing; they
    only show the code path works.

## 3. Phase C (in progress): what was added for the real run

* **Robust long runs.**
  * The Groq client retries with backoff (`GROQ_MAX_RETRIES`, default 8).
  * `run_pipeline --resume` saves results after every sample, skips finished
    samples and retries errored ones.
  * `--db-backup` keeps the SQLite DB on local disk and copies it to Drive
    after every sample, then restores it in a new session.
* **Hacked pairs.** They are stored with `hack_detected = 1`; `export --include-hacked`
  decides whether they are used. Results will be reported both ways (agreed).
* **5-fold cross-validation** (`experiments/cross_validate.py`).
  * Folds are grouped by sample.
  * Training and testing run per fold, and a finished fold is skipped on re-run.
  * Pooled accuracy has a bootstrap CI, alongside per-fold accuracies, the
    baselines, and benchmark transfer per fold.
  * The CI resamples pairs only, so it does not include training-run variance.
* **Notebook.** `notebooks/phase_c_colab.ipynb` replaces the stale
  `training/train.ipynb`.
* **Training record.** It now includes runtime, peak GPU memory and GPU name.

Still unverified until the Colab run:

* memory and time on a T4 at 2048 tokens,
* whether the de-anchored gold judge discriminates (the notebook stops at a
  gate if std < 0.02),
* Groq's daily limits for 120 samples.

### 3.1 First Colab attempt (2026-11-29): no data, and why

All 120 samples failed within seconds with
`404 model_not_found: The model 'llama-3.1-8b-instant' does not exist`.
Groq shut that model down for free and developer tiers on 2026-08-16
(recommended replacement: `openai/gpt-oss-20b`).
No data was produced, and nothing was wrong with the pipeline logic itself.

Fixes:

* **Models per role.**
  * The gold judge and rubric designer use `openai/gpt-oss-120b`; the scorer uses
    `openai/gpt-oss-20b`.
  * A stronger gold than proxy matches the proxy/gold setup this project borrows
    from Gao et al. 2022.
  * Groq rate limits apply per model, so two models give roughly twice the daily budget.
  * Reasoning effort is set to `low`.
  * The critic's LLM sentence is off by default, since it is never used for labels.
* **Fail fast.**
  * `run_pipeline` makes one preflight call per model.
  * It stops after the first sample with an unfixable error (wrong model id, bad key).
  * It stops cleanly (exit code 3) when the daily token cap is hit.
  * The notebook halts on any failed step instead of carrying on with empty data.
* **Robust parsing.** JSON is extracted even if a model adds prose or `<think>` blocks.

### 3.2 Second attempt (2026-11-29): 46 samples, then the daily cap

The gold judge discriminates now: on the first 40 samples the std of gold
scores is 0.28, versus 0 in the legacy run. The run stopped at Groq's daily
token cap on `openai/gpt-oss-120b`.

**Bug found.** The scorer (`gpt-oss-20b`) hit *its* daily cap first, but
`rubric_scorer.call_llm` replaced Groq's 429 text with a generic "rate limit
hit". The pipeline therefore could not tell that it was a daily limit and kept
going. For 31 more samples it spent gold-judge and designer tokens before
failing at scoring.

**Fix.** Groq's message is now preserved, so the run stops at the first
daily-limit error on any model. The stop message shows the model, its usage
and Groq's retry time. The limit is a rolling window, not a midnight reset.

### 3.3 A shortcut in the pair data, and the reward model learned it

Every preference pair is *(hand-written library rubric, one refined rubric)*,
because the designer starts from a BM25-retrieved rubric in
`agentrubric/rubrics/` and the pair compares it with its refinement. The two
sides look different on the surface: library rubrics are short and plain, and
refined ones are longer and heavy on markdown.

**First spotted on 2026-11-30, from the partial data.** On the first 35
pairs, the library rubric was "chosen" in 22 of 35 (63%), and in 18 of the 24
non-hacked pairs. CV was then changed to also report **prefer-shorter** and
**prefer-library-rubric** baselines and the gap to the strongest trivial
rule, before any model was trained on the full set.

**Confirmed on the full run (2026-12-01, 67 main pairs).**
* The library rubric is the better one in **64%** of pairs. In this data,
  "prefer shorter" and "prefer library" are the same rule.
* The reward model scores 0.597 [0.478, 0.716], **−0.045 [−0.150, +0.075]**
  against that rule. It beats prefer-longer only because prefer-longer is the
  shortcut reversed.
* On **78%** of held-out pairs, the model's pick is the shorter, library rubric.
  Its accuracy is 79% when the library rubric is the better one and 25% when
  the refined one is. Reward and rubric length correlate at r = −0.53.
* At this margin (0.02), refinement moved the rubric's score *away* from gold
  more often than toward it. That is a finding about the designer loop.

Phase D (`agentrubric/experiments/probes.py`) then showed the model is also
gamed by appended filler (see README §07). All numbers are reproduced by
`scripts/analyse_phase_c.py` from `docs/phase_c_run/results/`.
