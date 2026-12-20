# Architecture

This document explains how LiveModels is put together and why: the processes
you run, how data flows from a chat turn to a promoted adapter, the module
layout, and the invariants each component maintains.

## The learning loop

```mermaid
flowchart LR
    U[User / client] -->|chat| C[chat CLI / HTTP API]
    C -->|generate| E[Inference engine<br/>base + default adapter]
    C -->|save turn| DB[(SQLite: conversations)]
    U -->|"!good / !bad / !correct<br/>POST …/feedback"| C
    C -->|auto_enqueue| Q[(training_queue<br/>leased items)]
    W[Training worker] -->|reserve batch| Q
    W --> S[Safety: blocklist,<br/>policy keywords, PII]
    S --> F[Quality filters +<br/>active-learning selection]
    F --> T[LoRA SFT<br/>TRL SFTTrainer]
    T --> V{Evaluation gate<br/>held-out · anchors · smoke}
    V -->|pass| P[Promote: adapter registry]
    V -->|fail| R[Release items, record run]
    P -->|hot-swap| E
    P -.->|watcher| E2[Other servers]
    DB -->|prefs sync| PP[(preference pairs)] -->|review / approve| D[DPO training]
    P -.->|consolidate| M[Merged base model]
```

Three kinds of learning signal are captured:

| Signal                                  | Captured as                                | Trains                                                                |
| --------------------------------------- | ------------------------------------------ | --------------------------------------------------------------------- |
| `!correct <text>` / `{"correction": …}` | `Message.correction` (+ negative feedback) | SFT target becomes the correction; DPO pair (correction > original)   |
| `!good` / `!bad`                        | `Message.feedback`                         | SFT keeps positive / drops negative; DPO pairs across similar prompts |
| Conversation outcome                    | `Conversation.outcome`                     | Optional SFT filter (`--resolved-only`); DPO outcome pairs            |

## Processes and topologies

| Command                        | Role                                                                                                             |
| ------------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| `livemodels chat`              | Interactive session; optionally queues replies (`--auto-enqueue`) and trains in-process (`--auto-train`).        |
| `livemodels serve`             | OpenAI-compatible API. Loads the promoted adapter at startup and **follows promotions** via the adapter watcher. |
| `livemodels worker run`        | Standalone training worker (recommended for servers): trains, evaluates, promotes through the registry.          |
| `livemodels train sft/dpo`     | One-off training from the database or a JSONL file, with evaluation and optional `--promote`.                    |
| `livemodels eval`              | Re-evaluate any adapter on its saved holdout, a JSONL set, or recent conversations.                              |
| `livemodels consolidate merge` | Merge an adapter into a new base model with fidelity checks.                                                     |

All of them share one SQLite database (WAL mode, so concurrent readers don't
block the writer). Typical setups:

- **Laptop**: `chat` + periodic `train sft --promote`.
- **Single server**: `serve` (queues replies) + `worker run` (trains) as two
  processes. The worker promotes through the database, and the server picks the
  promotion up within `api.adapter_watch_seconds`.
- **All-in-one**: `serve --auto-train`. Simplest, but training competes with
  serving for the same GPU and event loop thread pool.

## Module map

```text
src/livemodels/
├── config.py              Pydantic config: defaults < YAML < LIVEMODELS_* env; strict keys
├── modeling.py            The only place models/tokenizers are loaded: device, dtype, precision, quantization
├── torch_device.py        cuda > mps > cpu resolution; device_map; cache clearing
├── observability.py       Logging (console/JSON), event→log bridge, Prometheus counters
├── core/                  Conversation/Message domain model; in-process EventBus
├── storage/               SQLAlchemy 2.0 typed schema + repositories; WAL engine factory
├── inference/             InferenceEngine ABC; Transformers + vLLM engines; LoRA manager; wrappers
├── training/
│   ├── formatter.py       Conversation → TrainingExample (structured messages + flat text)
│   ├── rendering.py       TrainingExample/pair → TRL records + loss masks (shared with eval)
│   ├── lora_trainer.py    SFT (TRL SFTTrainer, completion-only loss) + post-train evaluation
│   ├── dpo_trainer.py     DPO (TRL DPOTrainer; frozen base as implicit reference)
│   ├── safety.py          Blocked patterns, keyword policy, PII redaction (all text fields)
│   ├── filters.py         Length, dedupe (batch-scoped, near-dup), feedback, outcome, policy
│   ├── selection.py       Active learning: dedupe + signal-weighted + diversity sampling
│   ├── preference.py      DPO pair generation (corrections, feedback, outcomes)
│   ├── queue.py           Leased training queue (reserve → ack/release/discard)
│   ├── scheduler.py       time / data_volume / adaptive / manual triggers
│   ├── worker.py          The background train → evaluate → promote loop
│   ├── adapters.py        Persistent promotion registry (active + history, rollback)
│   ├── builders.py        Config → component construction (one place for every entry point)
│   └── runtime.py         Wires the always-on stack
├── evaluation/            Losses, paired comparison + bootstrap, anchors, smoke checks, gate, runner
├── consolidation/         Merge (fp32) + fidelity check + optional replay fine-tune
├── server/                FastAPI app factory, context, security, routes/
├── cli/                   Click commands (one module per command group)
├── experiments/           Bandit / split routing experiments, reports, policy replay
├── personality/, lora/    Persona and LoRA-variant registries for routing
├── extensions/            Versioned plugin contracts and loader
└── memory/, policy/, multistream/   [experimental] see EXPERIMENTAL.md
```

## Key design decisions

### 1. Train with the same template the model is served with

`training.chat_format: auto` (the default) stores each example's chat context
as structured messages (`TrainingExample.messages` + `response`). At training
time TRL renders them with the **model's own tokenizer chat template**, the
same template the inference engines use via `apply_chat_template`. This avoids
a subtle failure: an adapter trained on, say, ChatML but served with a Llama
template learns a format it never sees in production.

Explicit templates (`chatml`, `llama`, `alpaca`, `zephyr`) remain for models
without a chat template.

`training/rendering.py` is the one place that turns examples into token IDs
and loss masks. Training and evaluation both use it, so **the held-out loss is
measured on exactly the token sequence the trainer optimized**. It mirrors TRL's
tokenization, including BOS handling and EOS appending.

### 2. Nothing is promoted without evidence

Every training path (CLI SFT, worker, DPO) ends in an evaluation
(`evaluation/`), and the worker only promotes when the gate passes. See
[EVALUATION.md](EVALUATION.md). Each adapter directory is self-describing:

```text
<adapter>/
├── adapter_config.json, adapter_model.safetensors, tokenizer files
├── livemodels_holdout.jsonl     examples held out from training (re-evaluable)
├── livemodels_eval.json         the evaluation report and gate decision
└── training_lineage.json        run id, base model, data counts, metrics, settings
```

### 3. Queue leases, not deletes

The worker _reserves_ a batch (a lease with an expiry) and only _acks_ it after
a successful promotion. If evaluation fails, the batch is released for a later
attempt; items reserved more than `training.max_queue_attempts` times are
discarded. If the process crashes, expired leases return to the queue.
Examples blocked by safety or rejected by filters are discarded immediately.

### 4. Adapter state is persisted, and engines follow it

`training/adapters.py` keeps the **active adapter and a bounded history** in
the `training_state` table. Startup precedence is: explicit `--lora` >
promoted adapter > `model.lora_path`. Rollback walks back through history (it
doesn't toggle between two versions). Servers run an adapter watcher, so a
promotion by a separate worker process takes effect without a restart.

### 5. Engines own their concurrency; metadata is per request

- **Transformers engine.** A single `PeftModel` holds named adapters (LRU cache
  of `max_loaded_adapters`). An engine-owned lock serializes adapter selection
  and generation, so a hot-swap can't happen mid-generation. Generation runs in
  a worker thread, so `/healthz` stays responsive. Base-model requests use
  `disable_adapter()`; they never mutate shared state. The real-model e2e test
  asserts that base output is byte-identical before loading and after unloading
  an adapter.
- **vLLM.** Batches concurrent requests natively; adapters are passed per
  request as `LoRARequest`s.
- **Adapter semantics (both engines).** `lora_path=None` means the default
  (promoted) adapter, `""` means base, and a path means that adapter for one
  request.
- **Wrapper metadata.** Wrappers (policy, multistream) return their traces in
  `GenerationResult.metadata` and in a per-request `GenerationConfig.metadata_sink`,
  never on shared engine attributes, so concurrent requests can't see each
  other's metadata.

### 6. Safety before anything is stored for training

`SafetyProcessor` runs on every example and pair before training. It checks
blocked regexes and a keyword policy classifier, and handles PII with redact,
block, or allow. Redaction goes through `TrainingExample.map_text`, which
rewrites **every** text field, including the structured messages used for
chat-template training. Otherwise the structured copy would leak what the flat
copy redacted. Messages generated by LiveModels itself (e.g. policy
clarifications) are tagged `synthetic` and never become training data.

### 7. One loader, explicit precision

`modeling.py` decides device, dtype and quantization for all consumers:

| Device | Inference dtype (`auto`)     | Training (`precision: auto`)                       |
| ------ | ---------------------------- | -------------------------------------------------- |
| CUDA   | bf16 if supported, else fp16 | bf16 weights + bf16 AMP (fp16 + AMP on older GPUs) |
| MPS    | fp16                         | fp32 (MPS mixed precision is unreliable)           |
| CPU    | fp32                         | fp32                                               |

Quantization (`training.quantization: 4bit|8bit`) is opt-in, uses
`BitsAndBytesConfig`, and is rejected at config load on CPU/MPS.
`trust_remote_code` defaults to **off**.

### 8. Consolidation is verified, not assumed

Merging adds `B·A` deltas into base weights. Doing that directly in bf16 loses
precision; in the e2e test it changed logits by up to 2.6. The pipeline
therefore merges in fp32 and requires the merged model to reproduce base+LoRA
logits (`evaluation.merge_max_logit_diff`). It then measures what casting to
the saved dtype changes (`saved_top1_agreement`) and gates on that separately.

## Data model

| Table               | Purpose                              | Notes                                                                                               |
| ------------------- | ------------------------------------ | --------------------------------------------------------------------------------------------------- |
| `conversations`     | One per chat thread                  | `extra_metadata` holds persona/LoRA/experiment routing                                              |
| `messages`          | Turns                                | `feedback` (positive/negative), `correction`, `extra_metadata` (policy traces, `synthetic`)         |
| `training_queue`    | Leased examples                      | `status` pending/reserved/discarded, `attempts`, `priority` (corrections are high)                  |
| `training_examples` | DPO pairs (two rows per `pair_id`)   | `is_approved` pending/approved/rejected/mixed; tags and `prompt_messages` in metadata               |
| `training_runs`     | Every SFT/DPO/auto/consolidation run | metrics, evaluation report, error, lineage metadata                                                 |
| `training_state`    | Small JSON blobs                     | `scheduler`, `scheduler_manual_trigger`, `active_adapter`, `schema_version`, `<ns>_experiment:<id>` |
| `model_versions`    | Consolidated base models             |                                                                                                     |
| `memory_chains`     | [experimental] memory                |                                                                                                     |

Schema changes are additive and applied by `livemodels init` (idempotent).
`livemodels doctor` reports the recorded schema version.

## Configuration flow

`load_config()` reads YAML (`-c`, `$LIVEMODELS_CONFIG`, or `./livemodels.yaml`),
migrates legacy keys with a warning, then lets `LIVEMODELS_<SECTION>__<KEY>`
environment variables override. All sections reject unknown keys.
`training/builders.py` turns config into components, so `chat`, `serve`,
`worker` and `train` construct identical pipelines from the same settings.

## Extension points

Four versioned plugin contracts are available: inference engine, policy engine,
quality filter, and training selector. You can load them by entry point or by
`module:attr`. See [EXTENDING.md](EXTENDING.md). Config that names a plugin
executes that plugin's code, so treat config files and the environment as
trusted input.

## Failure behaviour (summary)

| Failure                                    | Behaviour                                                                                                                                                    |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Training raises                            | Run marked `failed`, batch released, worker backs off; pauses after `max_retries` consecutive failures                                                       |
| Evaluation fails the gate                  | Run marked `rejected`, adapter kept on disk with its report, batch released, nothing promoted; the worker waits `rejection_cooldown_seconds` before retrying |
| Promoted adapter deleted from disk         | Startup falls back to config/base with a warning; `doctor` flags it                                                                                          |
| Model fails to load at startup             | Server stays up; `/readyz` returns 503 with the error                                                                                                        |
| Client disconnects mid-stream              | Generation thread is signalled to stop; the engine lock is released                                                                                          |
| Persona/LoRA variant removed from registry | Conversations that used it fall back to the default instead of failing                                                                                       |

See [RUNBOOK.md](RUNBOOK.md) for operational responses.
