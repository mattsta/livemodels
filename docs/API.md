# HTTP API

`livemodels serve` exposes an OpenAI-compatible chat API plus endpoints for
feedback, operations and administration. Interactive documentation (OpenAPI)
is served at `/docs`.

## Authentication

With `api.require_api_key: true`, every `/v1/*` request needs a key, sent
either as `X-API-Key: <key>` (header name configurable) or
`Authorization: Bearer <key>` (what the OpenAI SDK sends).

**Admin** operations need a key from `api.admin_api_keys` (or, when that list
is empty, any client key):

- everything under `/v1/admin/`
- `POST /v1/worker/trigger`
- `POST /v1/experiments/…/reset`

`/`, `/healthz`, `/readyz`, `/metrics` and `/docs` are unauthenticated.

Errors use FastAPI's shape: `{"detail": "..."}` with 400 (bad request), 401
(auth), 404, 409 (conflict), 422 (validation) or 429 (rate limited, with
`Retry-After`).

## Chat

### `POST /v1/chat/completions`

OpenAI-compatible. Supported standard fields:

- `model`
- `messages` (roles `system` / `user` / `assistant`)
- `temperature`, `top_p`, `max_tokens`
- `stop`
- `stream`

`top_k` is accepted as an extension.

`model` may be any string. `"livemodels"` uses the default (promoted) adapter;
`"lora:<name>"` selects a named variant from the server's `--lora-file`.

LiveModels extensions (all optional):

| Field                                                                                                                 | Meaning                                                                                           |
| --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- |
| `conversation_id`                                                                                                     | Continue a stored conversation. Send full history as usual; only the newest user turn is appended |
| `persona`                                                                                                             | Named persona (system prompt + generation overrides)                                              |
| `persona_apply_mode`                                                                                                  | `if_missing_system` (default), `always_prepend`, `never`                                          |
| `persona_experiment`, `persona_variants`, `persona_experiment_strategy` (`bandit`\|`split`), `persona_experiment_key` | Route between personas                                                                            |
| `lora`                                                                                                                | Named LoRA variant                                                                                |
| `lora_experiment`, `lora_variants`, `lora_experiment_strategy`, `lora_experiment_key`                                 | Route between adapters                                                                            |

Response: a standard `chat.completion` object plus a `livemodels` block:

```json
{
  "id": "chatcmpl-…",
  "object": "chat.completion",
  "choices": [
    {
      "index": 0,
      "message": { "role": "assistant", "content": "…" },
      "finish_reason": "stop"
    }
  ],
  "usage": { "prompt_tokens": 21, "completion_tokens": 9, "total_tokens": 30 },
  "livemodels": {
    "conversation_id": "…",
    "assistant_message_id": "…",
    "persona": "default",
    "lora": null,
    "current_engine_lora": "/…/loras/auto/20261219-…",
    "engine": "transformers",
    "latency_ms": 412.3
  }
}
```

`finish_reason` is `length` when `max_tokens` was reached.

**Streaming** (`"stream": true`) returns `text/event-stream` chunks in OpenAI
format, ending with `data: [DONE]`. The final chunk before `[DONE]` carries
`finish_reason` and the same `livemodels` block (with `assistant_message_id`).
If generation fails mid-stream, an `{"error": {...}}` event is sent before
`[DONE]`.

With the OpenAI Python SDK, read the extension block via
`response.model_extra["livemodels"]`.

## Feedback and conversations

### `POST /v1/conversations/{conversation_id}/messages/{message_id}/feedback`

```json
{"feedback": "positive"}
{"feedback": "negative"}
{"correction": "What the answer should have been."}
```

- A correction implies negative feedback and becomes the training target.
- Only assistant messages accept feedback (400 otherwise), and an empty body is a 400.
- Feedback is idempotent per message for experiments. Re-sending is a no-op; changing the rating replaces the earlier one.

Response: `{"status": "ok", "feedback": "...", "has_correction": true, "experiments_updated": ["personality"]}`.

### `GET /v1/conversations/{conversation_id}`

Returns the conversation with messages, feedback and corrections.

### `DELETE /v1/admin/conversations/{conversation_id}` (admin)

Erases the conversation and all derived training data (queue, preference pairs,
memory, adapter holdout lines). See RUNBOOK §10 for what this does **not** do.

## Operations

| Endpoint                          | Description                                                                                                   |
| --------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `GET /healthz`                    | `{"status": "ok"}` while the process is up                                                                    |
| `GET /readyz`                     | 200 `{"ready": true, …}` when the model is loaded and the DB reachable; 503 with details otherwise            |
| `GET /metrics`                    | Prometheus metrics (see RUNBOOK §6)                                                                           |
| `GET /v1/models`                  | OpenAI-style model list: `livemodels`, the base model id, `lora:<name>` variants                              |
| `GET /v1/status`                  | Version, `conversations_total`, `queue_size`, `current_lora`, engine details                                  |
| `GET /v1/worker/status`           | Worker state, last cycle summary, scheduler status, queue stats, manual trigger                               |
| `POST /v1/worker/trigger` (admin) | `{"force": false}`: ask the worker to train on its next poll (`force` ignores the minimum-examples threshold) |

## Adapters (admin)

| Endpoint                           | Description                                                                                                             |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `GET /v1/admin/adapters`           | `active` (registry), `engine_default` (what this server serves), `pinned` (`--lora`), `history`                         |
| `POST /v1/admin/adapters/promote`  | `{"path": "/…/adapter", "force": false}`: load and promote. 409 if the adapter's evaluation failed and `force` is false |
| `POST /v1/admin/adapters/rollback` | Restore the previous adapter (or the base model)                                                                        |

Other servers sharing the database follow promotions within
`api.adapter_watch_seconds`.

## Personas, LoRA variants, experiments

| Endpoint                                              | Description                                                                                  |
| ----------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `GET /v1/personas`                                    | Built-in and file-defined personas                                                           |
| `GET /v1/loras`                                       | Variants from `--lora-file` and whether their paths exist                                    |
| `GET /v1/experiments/{namespace}`                     | Experiments in `personality` or `lora`                                                       |
| `GET /v1/experiments/{namespace}/report`              | Normalized report (pulls, mean reward, posterior means)                                      |
| `GET /v1/experiments/{namespace}/{id}`                | Raw state                                                                                    |
| `GET /v1/experiments/{namespace}/{id}/report`         | Report for one experiment                                                                    |
| `POST /v1/experiments/{namespace}/{id}/reset` (admin) | Delete experiment state                                                                      |
| `GET /v1/experiments/replay/policy`                   | [Experimental] descriptive scorecard of logged policy decisions (not an off-policy estimate) |
