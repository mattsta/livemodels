# Evaluation and promotion gates

Fine-tuning on a small stream of conversations can easily make a model worse:

- It overfits the latest few examples.
- It forgets general skills (_catastrophic forgetting_).
- It collapses into empty or repetitive output.

LiveModels evaluates **every** adapter it trains and, in always-on mode, only
promotes adapters that pass. This page explains what is measured, how to read
reports, and how to tune the gate.

Code: `src/livemodels/evaluation/`. Entry points: automatic after
`train sft`, `train dpo` and every worker cycle, or on demand with `livemodels eval`.

## What is measured

### 1. Held-out loss (did it learn?)

Before training, a deterministic slice of the batch is **held out**
(`evaluation.holdout_fraction`, default 10%):

- The slice is chosen by hashing each example's message id, so it's stable across runs.
- Batches smaller than `min_examples_for_holdout` (default 5) are not split.
- **Corrections are never held out**, because they are the most valuable training signal.

After training, LiveModels computes the **completion-only negative log-likelihood**
(NLL, nats per token) of the held-out replies under:

- the **candidate** adapter,
- the **baseline**, i.e. the adapter currently promoted (the worker continues
  from it), or the base model when nothing is promoted,
- the **base** model (always reported, for reference).

Prompts are tokenized exactly as the trainer saw them (`training/rendering.py`,
the model's chat template, the same loss mask), so this measures what training
optimized rather than an approximation of it.

Reported statistics:

| Field             | Meaning                                                                                                                                                  |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `mean_nll`        | Token-weighted mean NLL (lower is better); `perplexity = exp(mean_nll)`                                                                                  |
| `relative_change` | `(candidate − baseline) / baseline` on `mean_nll`. **Negative = better**                                                                                 |
| `win_rate`        | Fraction of examples where the candidate's per-token NLL is lower                                                                                        |
| `ci95`            | 95% paired-bootstrap interval of the mean per-example NLL delta (1000 resamples, seeded). An interval entirely below 0 means the improvement isn't noise |

The held-out set is saved as `livemodels_holdout.jsonl` next to the adapter, so
`livemodels eval --adapter <dir>` can re-score it later, for example against a
newer adapter with `--baseline`.

### 2. Anchor set (did it forget?)

A fixed **anchor set** of general prompts with reference answers is scored under
the candidate and the **base** model. The built-in set has 32 short items
covering facts, arithmetic, reasoning, code, language, instruction following,
multi-turn recall and system-prompt adherence.

A large relative increase in anchor NLL means the adapter is damaging general
capability. This is the classic failure of narrow fine-tuning, and the
held-out check alone can't see it.

Use your own anchors (`evaluation.anchors: path/to/anchors.jsonl`, same JSONL
format as training data) to protect the capabilities _you_ care about: your
product's core tasks, tone, safety refusals.

### 3. Generation smoke checks (does it still talk?)

Greedy generations on a few held-out prompts are checked for **empty**
responses (fewer than `smoke_min_chars`) and **prompt echo** (similarity to the
prompt ≥ `smoke_max_echo_ratio`). These catch broken adapters (wrong template,
exploding loss) that loss metrics can miss.

## The gate

| Check               | Passes when                                                                   | Config                                                                             |
| ------------------- | ----------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| `holdout_loss`      | `relative_change ≤ max_holdout_regression`                                    | `evaluation.max_holdout_regression` (default `0.02`: up to 2% worse than baseline) |
| `anchor_forgetting` | anchor `relative_change` vs base `≤ max_anchor_regression`                    | `evaluation.max_anchor_regression` (default `0.10`; `null` disables)               |
| `generation_smoke`  | empty ratio ≤ `smoke_max_empty_ratio` and echo ratio ≤ `smoke_max_echo_ratio` | `evaluation.smoke_*`, `require_smoke`                                              |

A check is **skipped** (not failed) when it can't be computed meaningfully,
e.g. fewer than `min_holdout_examples` held-out examples. The gate passes if no
check fails. With `evaluation.gate_promotion: true` (default) the worker never
promotes a failing adapter. `livemodels adapters promote` refuses one unless
you pass `--force`.

### Choosing thresholds

- **`max_holdout_regression`**:
  - `0.02` tolerates noise on small holdouts.
  - `0.0` requires the candidate to be at least as good as the current adapter.
  - A negative value such as `-0.01` requires a strict improvement.
- **`max_anchor_regression`**: start at `0.10`. If you _want_ a strong style
  shift (e.g. always answer in a specific format), anchor NLL will rise
  legitimately; raise the limit deliberately rather than disabling it, or use
  custom anchors in the target style.
- **Holdout size**: with fewer than ~20 held-out examples, rely on `ci95` and
  `win_rate`, not just the point estimate.

## Reading a report

`livemodels_eval.json` (also printed by `train` and `eval`, and stored on the
training run):

```text
Post-training evaluation: PASS  (candidate=default, baseline=base)
 Check              Result  Detail
 holdout_loss       pass    held-out NLL 2.1014 (base) -> 0.0213 (-99.0%), win rate 100%
 anchor_forgetting  pass    anchor NLL vs base +23.1% over 32 prompts
 generation_smoke   pass    empty 0%, echo 0% over 2 prompts

 Loss (nats/token, lower is better)
 Set                     Examples  Baseline  Candidate  Δ rel    Win rate  95% CI Δ
 held-out (base)                2    2.1014     0.0213  -99.0%   100%      [-2.097, -2.064]
 anchors vs base (base)        32    1.2402     1.5264  +23.1%    12%      [+0.233, +0.456]
```

This example is real output from the end-to-end test. It teaches
SmolLM2-135M a distinctive answer style with an aggressive learning rate:

- **Held-out loss collapsed** (−99.0%, CI far below zero): the style was learned.
- **Anchor loss rose 23.1%**, and was worse on 88% of the 32 prompts with a CI
  entirely above zero: the model got worse at general prompts. The test
  sets `max_anchor_regression: 0.5` so the rest of the pipeline can be
  exercised; **under the default 0.10, this adapter is rejected.** A lower
  learning rate, fewer epochs, a lower rank, or more diverse training data are
  the usual fixes.

## DPO adapters

DPO optimizes a preference margin rather than likelihood of a target, so
held-out NLL isn't the right success metric. After `train dpo`, LiveModels
reports TRL's final **reward accuracy** (how often the policy prefers `chosen`
over `rejected` relative to the reference model) and runs the **anchor** and
**smoke** checks to guard against regressions.

## Consolidation checks

`consolidate merge` verifies the merge itself:

| Metric                                     | Meaning                                                                                               | Gate                                                       |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| `max_abs_logit_diff`                       | Max \|logit\| difference between base+adapter and the merged model, computed in fp32 on probe prompts | `≤ evaluation.merge_max_logit_diff` (0.5; typically ~1e-4) |
| `saved_top1_agreement`                     | Next-token agreement after casting the merged model to its saved dtype (e.g. bf16)                    | `≥ evaluation.merge_min_top1_agreement` (0.90)             |
| `anchor_relative_change` (with `--replay`) | Anchor NLL change caused by the replay fine-tune                                                      | `≤ max_anchor_regression`                                  |

Use `consolidation.save_dtype: float32` if you need a lossless merged model.

## Limitations

These checks are signals, not proof of quality.

- **NLL measures fit, not correctness.** A lower loss on held-out replies means
  the adapter predicts _your users' accepted answers_ better. It doesn't verify
  facts. Corrections make the targets better than raw model output, but review
  matters.
- **Small samples are noisy.** Prefer CI and win rate when the holdout is small.
- **The built-in anchors are generic and short.** They detect broad forgetting,
  not regressions in a specialised domain. Add domain anchors.
- **For task-level metrics** (exact match, pass@k, human ratings, LLM-as-judge),
  run your own harness against `livemodels serve` with `model="lora:<name>"`, or
  load the adapter directly with PEFT.
