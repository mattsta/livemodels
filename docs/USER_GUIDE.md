# User guide

This guide covers day-to-day use: choosing a model, chatting and giving
feedback, training and evaluating adapters, managing which adapter is live,
preference (DPO) training, personas and routing experiments, and the HTTP API.
For deployment see [RUNBOOK.md](RUNBOOK.md); for every setting see
[CONFIGURATION.md](CONFIGURATION.md).

All commands are shown as `livemodels …`. Inside the repo, prefix them with
`uv run` (or activate `.venv`).

## 1. Setup

```bash
uv sync
livemodels doctor            # environment, devices, precision, config, storage, model cache
livemodels config init       # optional: writes a commented ./livemodels.yaml (auto-loaded)
livemodels init              # creates ./livemodels-data/{livemodels.db,loras,models}
```

Global options apply to every command:

```text
livemodels [-c config.yaml] [-v] [-y] [--log-format json] [--log-level DEBUG] <command>
```

- `-c` selects a config file (otherwise `$LIVEMODELS_CONFIG`, then `./livemodels.yaml`).
- `-v` gives debug logs and full tracebacks.
- `-y` answers yes to confirmation prompts. Prompts refuse to run without a TTY unless `-y` is given.

### Choosing a model

Any Hugging Face causal LM with a chat template works. Start small and scale up:

| Model                                                               | Size     | Good for                                                  |
| ------------------------------------------------------------------- | -------- | --------------------------------------------------------- |
| `HuggingFaceTB/SmolLM2-135M-Instruct`                               | 0.27 GB  | Testing the pipeline in minutes on CPU                    |
| `Qwen/Qwen2.5-0.5B-Instruct` (default)                              | 1 GB     | Laptops (MPS/CPU)                                         |
| `Qwen/Qwen2.5-1.5B-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 3–3.5 GB | Laptops with 16 GB+, small GPUs                           |
| `Qwen/Qwen2.5-7B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3`    | 15 GB    | 24 GB GPU, or 12–16 GB with `training.quantization: 4bit` |

Set it with `model.model_path` (YAML), `LIVEMODELS_MODEL__MODEL_PATH`, or
`--model` on `chat`/`serve`/`train`. The default `target_modules` match
Llama/Qwen/Mistral-style models. For other architectures use
`training.target_modules: ["all-linear"]`.

Adapters are tied to the base model they were trained on. `livemodels doctor`
and `adapters promote` warn on a mismatch.

## 2. Chat and feedback

```bash
livemodels chat                         # uses the promoted adapter, if any
livemodels chat --lora ./path/to/adapter
livemodels chat --base                  # ignore adapters
livemodels chat --resume <conversation-id>
livemodels chat --persona concise
```

In-chat commands:

| Command                               | Effect                                                                                                |
| ------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `!good` / `!bad`                      | Rate the last reply (positive/negative feedback)                                                      |
| `!correct <text>`                     | Record what the reply _should_ have been. It becomes the training target and marks the reply negative |
| `!id`                                 | Print the conversation id                                                                             |
| `!new`                                | Save and start a new conversation                                                                     |
| `!save`, `!quit` (or Ctrl-D), `!help` |                                                                                                       |

Every turn is saved unless `--no-save`. Corrections are the most valuable
signal: they train SFT directly and produce high-confidence DPO pairs.

## 3. Training an adapter (SFT)

```bash
livemodels train sft --dry-run                 # what data would be used
livemodels train sft                           # all stored conversations
livemodels train sft --positive-only           # only rated-good replies (+ corrections)
livemodels train sft --since 2026-01-01 --resolved-only
livemodels train sft --data examples.jsonl -o ./my-adapter
livemodels train sft --promote                 # promote if evaluation passes
livemodels train sft --resume ./previous-adapter
```

The data pipeline is: format → safety (blocked patterns, policy, PII) → quality
filters (length, near-duplicate, feedback) → optional active-learning selection.
The CLI prints how many examples each step kept.

**JSONL training data** (`--data`, also used for evaluation sets): one object
per line with the chat context and target reply:

```json
{
  "messages": [
    { "role": "system", "content": "Be brief." },
    { "role": "user", "content": "2+2?" }
  ],
  "response": "4."
}
```

Useful knobs (flags override config): `--rank`, `--epochs`, `--batch-size`,
`--lr`, `--format` (`auto` uses the model's chat template; leave it unless your
model has none), and `--train-on-inputs`. Precision and quantization come from
`training.precision` / `training.quantization`.

Output goes to `<data_dir>/loras/sft-<timestamp>/` unless you pass `-o`. The
directory also holds `livemodels_holdout.jsonl`, `livemodels_eval.json` and
`training_lineage.json`. See them with `livemodels train runs` and
`livemodels train show <run-id>`.

## 4. Evaluating

Training evaluates automatically. To (re-)evaluate any adapter:

```bash
livemodels eval --adapter ./my-adapter                       # on its saved holdout + anchors
livemodels eval --adapter ./new --baseline ./current         # compare two adapters
livemodels eval --adapter ./my-adapter --data my-evalset.jsonl
livemodels eval --adapter ./my-adapter --anchors ./my-anchors.jsonl --json > report.json
```

Exit code 0 means the gate passed, 3 means it failed, and 1 means an error. That
makes `eval` usable in scripts and CI. [EVALUATION.md](EVALUATION.md) explains
every number and threshold.

## 5. Managing the live adapter

```bash
livemodels adapters list              # adapters on disk with eval status; ● = active
livemodels adapters current           # active adapter and promotion history
livemodels adapters promote ./my-adapter      # refuses adapters whose eval failed (--force to override)
livemodels adapters rollback          # previous adapter (repeat to go further back)
livemodels adapters clear             # serve the base model
```

`chat`, `serve` and `worker run` all start from the promoted adapter. Running
servers pick up a new promotion within `api.adapter_watch_seconds` (default 15),
or immediately via `POST /v1/admin/adapters/promote`.

## 6. Always-on learning

With `training.auto_enqueue: true`, every reply is queued as a training example.
Corrections are queued at high priority, and replies rated negative without a
correction are skipped. A worker trains when the scheduler triggers:

| `training.trigger_type` | Trains when                                                                                                                       |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `time`                  | `training_interval_hours` have passed and the queue has ≥ `min_examples_for_training`                                             |
| `data_volume`           | the queue has ≥ `min_examples_for_training`                                                                                       |
| `adaptive`              | the queue reaches 80% of `max_examples_per_batch`, or half an interval has passed and the queue has ≥ `min_examples_for_training` |
| `manual`                | only on `livemodels worker trigger [--force]` / `POST /v1/worker/trigger`                                                         |

```bash
livemodels chat --auto-train                # learn in-process while you chat
livemodels serve                            # with auto_enqueue: true in config…
livemodels worker run                       # …and a separate worker process
livemodels worker run --once --force        # a single cycle now (cron-friendly)
livemodels worker status | trigger | queue-peek | queue-clear
```

Each cycle:

1. Reserve a batch.
2. Run safety and filters.
3. Train, continuing from the promoted adapter.
4. Evaluate against the promoted adapter.
5. **Promote only if the gate passes** (`evaluation.gate_promotion`).

Rejected batches are released for a later attempt after `training.rejection_cooldown_seconds`
(default 1 h), so the same data isn't retrained immediately. Every cycle is listed in
`livemodels train runs`.

## 7. Preference learning (DPO)

DPO teaches the model to prefer one answer over another. Pairs come from three sources:

- **Corrections**: correction beats original (confidence 0.95).
- **Feedback**: a positively rated reply beats a negatively rated reply to a similar prompt (0.7).
- **Outcomes**: a resolved conversation beats an abandoned one with a similar prompt (0.6).

```bash
livemodels prefs sync                         # generate pairs from conversations (status: pending)
livemodels prefs list --status pending
livemodels prefs review --cluster --diff      # interactive: approve / reject / tag / skip
livemodels prefs approve <pair-id>            # or: prefs bulk-approve --min-confidence 0.9 --dry-run
livemodels prefs tag --mode add --tag style:concise <pair-id>
livemodels prefs export -o pairs.jsonl --status pending   # offline review…
livemodels prefs import -i pairs.reviewed.jsonl           # …and back

livemodels train dpo                          # approved pairs only
livemodels train dpo --tag style:concise      # a targeted preference set
```

Pairs are approval-gated so you don't reinforce mistakes. DPO reports the final
training reward accuracy (how often the chosen answer is preferred) and runs
anchor/smoke checks on the result.

## 8. Personas and routing experiments

Personas are system prompt and generation settings packages. The built-ins are
`default`, `concise`, `thorough` and `socratic`. Add your own with
`--persona-file personas.yaml`:

```yaml
- name: support
  description: Friendly product support
  system_prompt: You are a concise, friendly support agent for Acme.
  generation: { temperature: 0.3, max_tokens: 400 }
```

`livemodels persona list` and `livemodels persona show <name>` display them.

**Experiments** route conversations between variants and learn from feedback:

```bash
# Thompson-sampling bandit over personas, updated by !good/!bad
livemodels chat --persona-experiment tone --persona-variant concise --persona-variant thorough

# Fixed A/B split by cohort key (stable assignment, outcome tracking only)
livemodels chat --persona-experiment tone --persona-experiment-strategy split \
                --persona-experiment-key user-42 --persona-variant concise --persona-variant thorough

# Route between named adapters (loras.yaml: [{name: a, path: ./loras/a}, …])
livemodels chat --lora-file loras.yaml --lora-experiment v2-test --lora-variant a --lora-variant b

livemodels experiments report --namespace personality
```

Rewards are idempotent per message. Re-rating the same reply doesn't double
count, and changing a rating replaces the earlier one. An experiment id can't
switch strategy; use a new id instead.

## 9. Consolidation (merging into a new base)

After many adapter generations you can bake the active adapter into a new base model:

```bash
livemodels consolidate merge --lora ./my-adapter            # → <data_dir>/models/merged-<time>
livemodels consolidate merge --lora ./my-adapter --replay   # + short full fine-tune on resolved chats
livemodels chat --model <data_dir>/models/merged-<time>
```

The merge runs on CPU in fp32. It is verified to reproduce base+adapter outputs,
and the effect of saving in the base model's dtype is measured. Set
`consolidation.save_dtype: float32` for a lossless copy. After switching
`model.model_path` to the merged model, start fresh adapters from it.

## 10. HTTP API

```bash
livemodels serve                       # 127.0.0.1:8000; interactive docs at /docs
```

The endpoint is OpenAI-compatible, so any OpenAI SDK works. Use `model="livemodels"`
for the default adapter, or `model="lora:<name>"` for a variant from `--lora-file`.
LiveModels-specific request fields (`conversation_id`, `persona`, experiments, …)
and the response's `livemodels` block are described in [API.md](API.md).

```python
import httpx
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
resp = client.chat.completions.create(
    model="livemodels", messages=[{"role": "user", "content": "Hi"}]
)
meta = resp.model_extra["livemodels"]  # conversation_id, assistant_message_id, …

httpx.post(
    f"http://127.0.0.1:8000/v1/conversations/{meta['conversation_id']}"
    f"/messages/{meta['assistant_message_id']}/feedback",
    json={"feedback": "positive"},
)
```

To continue a conversation, pass `conversation_id` with the full message
history; only the newest user turn is appended.

## 11. Troubleshooting

| Symptom                                                   | Fix                                                                                                                    |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Anything odd                                              | `livemodels doctor` first, then re-run with `-v`                                                                       |
| `Invalid configuration: … Extra inputs are not permitted` | A typo in YAML; `livemodels config validate FILE` shows the key                                                        |
| Training is very slow                                     | You're on CPU (`doctor` says so). Use a smaller model, or MPS/CUDA                                                     |
| Out of memory while training                              | Lower `training.batch_size`, `training.max_seq_length`; enable `gradient_checkpointing`; on CUDA, `quantization: 4bit` |
| `eval` exits 3                                            | The gate failed; read `livemodels_eval.json` / the printed table ([EVALUATION.md](EVALUATION.md))                      |
| Adapter "learned" but chat output unchanged               | Check `adapters current`. `chat --base` ignores adapters, and a running server needs the watcher or a restart          |
| `No training examples`                                    | Chat first, or relax `filter.*` / drop `--positive-only`                                                               |
| Model download fails offline                              | Pre-download with `huggingface-cli download <model>` or point `model_path` at a local directory                        |
