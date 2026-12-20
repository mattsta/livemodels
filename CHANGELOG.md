# Changelog

All notable changes are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/) (pre-1.0: minor versions may break).

## [Unreleased]

## [0.1.0] - First public release

### Features

- Chat CLI and OpenAI-compatible HTTP API (streaming, `/v1/models`) with
  inline feedback (`!good`, `!bad`, `!correct`) and a feedback endpoint.
- LoRA SFT on stored conversations (corrections become targets), and DPO on
  reviewed preference pairs (`prefs sync/review/approve`, tags, JSONL export/import).
- Training data rendered with the base model's own chat template
  (`training.chat_format: auto`), avoiding train/serve template skew.
- **Accuracy validation** (`livemodels.evaluation`):
  - held-out completion NLL vs the current adapter or base, with win rate and a paired-bootstrap 95% CI
  - built-in anchor set for catastrophic-forgetting detection
  - generation smoke checks
  - a configurable promotion gate
  - `livemodels eval`, with exit code 3 when the gate fails
- Always-on learning: leased training queue, schedulers (`time`,
  `data_volume`, `adaptive`, `manual`), a background worker
  (`livemodels worker run [--once]`) that evaluates before promoting, and
  adapter hot-swap.
- Persistent adapter registry with promote/rollback/clear (`livemodels adapters …`,
  admin API). Servers follow promotions automatically.
- Consolidation: fp32 merge with merge-fidelity and saved-dtype checks;
  optional replay fine-tune gated on anchor loss.
- Operations:
  - `livemodels doctor` and `config show/validate/init`
  - `status --json`
  - `/healthz`, `/readyz` and Prometheus `/metrics`
  - JSON logging
  - lineage, holdout and evaluation artifacts in every adapter directory
- Privacy: PII redaction across all training-data fields, and
  `livemodels conversations delete` / `DELETE /v1/admin/conversations/{id}`
  for erasure.
- Security: API keys with a separate admin scope, constant-time key
  comparison, rate limiting, `trust_remote_code` off by default, localhost
  bind by default.
- Personas, persona/LoRA routing experiments (Thompson bandit or hash split)
  with idempotent, concurrency-safe feedback updates.
- Plugin contracts for inference engines, quality filters, training selectors
  and policies.
- Experimental (off by default): memory chains with replay, a policy layer, and
  multi-stream generation. See `docs/EXPERIMENTAL.md`.

### Changes for users of pre-release development builds

- **Config:** sections now reject unknown keys, and environment variables
  override YAML (previously the reverse). Legacy keys are migrated with a
  warning:
  - `training.load_in_4bit/8bit` → `training.quantization`
  - `training.validation_*` → `evaluation.smoke_*`
  - `rehearsal` removed
- **Storage:** state now defaults to `./livemodels-data/` (DB, `loras/`,
  `models/`). Set `storage.data_dir` (or the individual paths) to keep an old
  layout.
- **Defaults:**
  - model `Qwen/Qwen2.5-0.5B-Instruct`
  - `chat_format: auto`
  - `dtype/precision: auto`
  - `quantization: none`
  - `max_tokens: 512`
  - `serve --host 127.0.0.1`
  - `memory_training.enabled: false`
  - `consolidation.replay_ratio: 0`
- **Dependencies** move to current majors: torch 2.16, transformers 5, TRL 1.x,
  PEFT 0.22, datasets 5, SQLAlchemy 2.1 (the previous trainer code failed
  against current TRL). vLLM is no longer a package extra; install it
  separately (`uv pip install vllm`) because it pins its own torch version.
- `data_volume` scheduling now triggers at `min_examples_for_training`.
- Policy `mode: full` requires a trained `sambear.checkpoint_path`.
- Memory "rehearsal" was removed (it trained on generated text unrelated to block content).
