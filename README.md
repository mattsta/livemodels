# LiveModels

**Continuous learning for local LLMs.** Chat with a model, rate or correct its
answers, and LiveModels turns that feedback into LoRA adapters (SFT and DPO).
Each adapter is **evaluated against a held-out set and a general-capability
anchor set** before it's promoted, and you can roll back at any time.

[![CI](https://github.com/mattsta/livemodels/actions/workflows/ci.yml/badge.svg)](https://github.com/mattsta/livemodels/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20|%203.12%20|%203.13-blue)
![Status](https://img.shields.io/badge/status-alpha-orange)

```text
 chat / API ──► conversations + feedback (!good  !bad  !correct …)
                       │
                       ▼
            safety (PII redaction) ─► quality filters ─► training queue
                       │
                       ▼
        LoRA training (SFT / DPO, model's own chat template)
                       │
                       ▼
   evaluation gate: held-out loss · anchor-set forgetting · smoke checks
                       │ pass
                       ▼
      promote ─► hot-swapped into serving ─► (optional) merge into base
```

## Why

Prompting and RAG don't change what a model _is_. Fine-tuning does, but a
one-off fine-tune drifts out of date and it's easy to make a model worse without
noticing. LiveModels closes the loop. The model learns from the conversations
you actually have, and every update has to **prove** it helped (and didn't hurt)
before it serves traffic.

## Features

- **Feedback capture**: CLI chat and an OpenAI-compatible HTTP API, with `!good`, `!bad` and `!correct <better answer>` in the CLI or a feedback endpoint over HTTP.
- **Training**: LoRA SFT on conversations (corrections become the target), plus DPO on reviewed preference pairs. Training data is rendered with the **model's own chat template**, so there's no train/serve skew.
- **Accuracy validation**: each adapter gets held-out NLL vs the current adapter (or base), with a paired bootstrap CI and win rate. An anchor set catches catastrophic forgetting, and generation smoke checks run too. The gate is configurable. Details in [docs/EVALUATION.md](docs/EVALUATION.md).
- **Always-on mode**: a background worker trains on a schedule, gates, promotes, and hot-swaps adapters into a running server. Queue items are leased, so a crash never loses data.
- **Operations**: `livemodels doctor`, `status`, `adapters promote/rollback`, `/healthz`, `/readyz`, `/metrics` (Prometheus), JSON logs, and per-run lineage artifacts.
- **Safety**: PII redaction on every text field (including structured chat context), configurable blocked patterns, and API keys with a separate admin scope.
- **Portability**: CUDA, Apple Silicon (MPS, macOS 15+) and CPU, with device and precision chosen automatically. QLoRA (4/8-bit) and vLLM serving on Linux + NVIDIA.
- **Consolidation**: merge an adapter into a new base model with an fp32 merge-fidelity check.

## Install

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/) (or pip).

```bash
git clone https://github.com/mattsta/livemodels && cd livemodels
uv sync                       # creates .venv with everything needed
uv run livemodels doctor      # checks Python, torch, devices, config, storage

# optional extras
uv pip install vllm           # vLLM serving (Linux + CUDA; pins its own torch, so use a dedicated env)
uv sync --extra quant         # QLoRA via bitsandbytes (Linux + CUDA)
uv sync --extra embeddings    # sentence-transformers similarity backends
```

`pip install -e .` works too; the `livemodels` command is the entry point either way.

## Five-minute tour

The default model is `Qwen/Qwen2.5-0.5B-Instruct` (≈1 GB), which runs on any laptop.

```bash
uv run livemodels init                    # create ./livemodels-data (DB, adapters)
uv run livemodels chat                    # talk; rate replies as you go
```

```text
You: What's the capital of Australia?
Assistant: Sydney is the capital of Australia.
You: !correct The capital of Australia is Canberra.
✏ correction recorded (it will be the training target)
You: !quit
```

```bash
uv run livemodels train sft --promote     # train, evaluate, promote if it passes
uv run livemodels eval --adapter ./livemodels-data/loras/sft-<time>   # re-check any time
uv run livemodels chat                    # now uses the promoted adapter
uv run livemodels adapters rollback       # changed your mind? one command
```

Training prints a report like this one, from the end-to-end test: SmolLM2-135M
taught a "pirate" answer style with a deliberately aggressive learning rate.

```text
Post-training evaluation: PASS  (candidate=default, baseline=base)
 holdout_loss       pass   held-out NLL 2.1014 (base) -> 0.0213 (-99.0%), win rate 100%
 anchor_forgetting  pass   anchor NLL vs base +23.1% over 32 prompts
 generation_smoke   pass   empty 0%, echo 0% over 2 prompts
```

The adapter learned the style (held-out loss −99.0%). It also got noticeably
worse at general prompts (+23.1% on the anchor set). That test loosens the
forgetting limit to 50%; under the default 10% limit, this adapter would have
been **rejected**.

## Serve it

```bash
uv run livemodels serve                   # http://127.0.0.1:8000, docs at /docs
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused-locally")
reply = client.chat.completions.create(
    model="livemodels", messages=[{"role": "user", "content": "Hi!"}]
)
print(reply.choices[0].message.content)
```

Feedback over HTTP, using the IDs returned in the response's `livemodels` field:

```bash
curl -X POST http://127.0.0.1:8000/v1/conversations/$CID/messages/$MID/feedback \
     -H 'content-type: application/json' -d '{"correction": "A better answer."}'
```

For always-on learning, run the server and a training worker side by side:

```bash
uv run livemodels -c configs/examples/always-on.yaml serve
uv run livemodels -c configs/examples/always-on.yaml worker run
```

## Documentation

| Guide                                                                                 | For                                                                            |
| ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| [User guide](docs/USER_GUIDE.md)                                                      | Chat, feedback, SFT/DPO training, evaluation, adapters, personas, experiments  |
| [Evaluation](docs/EVALUATION.md)                                                      | How accuracy is measured and gated, and how to read the reports                |
| [Architecture](docs/ARCHITECTURE.md)                                                  | Components, data flow, design decisions, storage schema                        |
| [Runbook](docs/RUNBOOK.md)                                                            | Deployment, sizing, monitoring, backup/restore, upgrades, incidents            |
| [Configuration](docs/CONFIGURATION.md)                                                | Every setting, with type and default (generated from code)                     |
| [HTTP API](docs/API.md)                                                               | Endpoint reference                                                             |
| [Extending](docs/EXTENDING.md)                                                        | Plugin contracts for engines, filters, selectors, policies                     |
| [Experimental features](docs/EXPERIMENTAL.md)                                         | Memory chains, policy layer, multi-stream: status and caveats                  |
| [Status](STATUS.md)                                                                   | What is stable, experimental or unverified; validation record; next milestones |
| [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md) |                                                                                |

## Status

LiveModels is **alpha**. The core loop is covered by unit tests and by an
end-to-end test that trains, evaluates, serves, runs the worker, does DPO and
consolidates with a real model (`uv run python scripts/dev.py e2e`):

- chat and API
- feedback
- SFT, DPO and evaluation
- adapter promotion and rollback
- the background worker
- consolidation

Features under [EXPERIMENTAL](docs/EXPERIMENTAL.md) are off by default and not
recommended for production. vLLM, QLoRA and multi-GPU paths haven't been
exercised on CUDA hardware yet. [STATUS.md](STATUS.md) has the full capability
matrix and validation record.

Choose a base model you are licensed to fine-tune; adapters inherit its license terms.

## License

No license has been chosen yet. Until one is added, all rights are reserved.
