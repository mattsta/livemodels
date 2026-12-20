# Operations runbook

How to deploy, monitor, back up, upgrade and troubleshoot LiveModels. Read
[ARCHITECTURE.md](ARCHITECTURE.md) first for the moving parts.

## 1. Deployment topologies

| Topology                       | Processes                                                        | Use when                                                                  |
| ------------------------------ | ---------------------------------------------------------------- | ------------------------------------------------------------------------- |
| **Desktop**                    | `livemodels chat` (+ `train sft --promote` occasionally)         | Personal use; no server                                                   |
| **API + worker** (recommended) | `livemodels serve` and `livemodels worker run`                   | Anything multi-user. Serving stays responsive while training runs         |
| **All-in-one**                 | `livemodels serve --auto-train`                                  | Small, low-traffic setups. Training and serving share one process and GPU |
| **Cron training**              | `serve` + `livemodels worker run --once` from cron/systemd timer | Predictable training windows (e.g. nightly)                               |

Run **one API server per database** when experimental memory chains are enabled
(their per-conversation locking is per process). Otherwise, multiple servers
can share a database file on the same host. SQLite runs in WAL mode with a 10 s
busy timeout. For multiple hosts, put one server behind the load balancer per
data directory. The database layer is SQLAlchemy, but only SQLite is tested.

## 2. Sizing

Approximate memory for LoRA training (batch 4, seq 1024). Leave headroom for activations:

| Model | Inference (bf16/fp16) | LoRA training bf16 | QLoRA 4-bit |
| ----- | --------------------- | ------------------ | ----------- |
| 0.5B  | 1–2 GB                | 4–6 GB             | n/a         |
| 1.5B  | 3–4 GB                | 8–12 GB            | 4–6 GB      |
| 7B    | 15–16 GB              | 24–40 GB           | 10–16 GB    |
| 14B   | 28–30 GB              | 48–80 GB           | 16–24 GB    |

- On **MPS/CPU** training uses fp32 weights (≈4 bytes/param), roughly double the bf16 figures. Use ≤1.5B models on laptops.
- In the **API + worker** topology on one GPU, the serving process holds one copy of the model and the worker loads a second during training. Budget for both, or set `vllm.gpu_memory_utilization` accordingly.
- **Disk:** each adapter is small, rank × hidden size × layers (≈10–200 MB). Consolidated models are full-size. The database grows ≈1–5 KB per turn.

## 3. Installation

**Linux + NVIDIA**

```bash
git clone https://github.com/mattsta/livemodels /opt/livemodels && cd /opt/livemodels
uv sync --locked --extra quant                   # omit if you don't need QLoRA
uv pip install vllm                              # optional; vLLM pins its own torch version
uv run livemodels doctor
```

**macOS (Apple Silicon)**: `uv sync`; MPS is detected automatically. torch 2.16
needs **macOS 15+** for MPS. On older macOS, LiveModels detects that the GPU
kernels fail and falls back to CPU, and `livemodels doctor` says so. vLLM and
bitsandbytes are unavailable; use `model.engine: transformers`,
`training.quantization: none`.

**Offline / air-gapped**: pre-fetch models (`huggingface-cli download <model>`)
or set `model.model_path` to a local directory, then export `HF_HUB_OFFLINE=1`.
`livemodels doctor` reports whether the model is in the local cache.

## 4. Configuration and secrets

Start from `configs/examples/production.yaml`. Keep secrets out of YAML:

```bash
# /etc/livemodels/env  (mode 0600)
LIVEMODELS_CONFIG=/etc/livemodels/livemodels.yaml
LIVEMODELS_API__API_KEYS=["client-key-1","client-key-2"]
LIVEMODELS_API__ADMIN_API_KEYS=["admin-key"]
HF_TOKEN=...            # only for gated models
```

Validate before every deploy:

```bash
livemodels config validate /etc/livemodels/livemodels.yaml
livemodels -c /etc/livemodels/livemodels.yaml config show      # secrets are masked
```

## 5. Running under systemd

```ini
# /etc/systemd/system/livemodels-api.service
[Unit]
Description=LiveModels API
After=network-online.target

[Service]
User=livemodels
WorkingDirectory=/opt/livemodels
EnvironmentFile=/etc/livemodels/env
ExecStart=/opt/livemodels/.venv/bin/livemodels serve --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=5
TimeoutStopSec=60

[Install]
WantedBy=multi-user.target
```

```ini
# /etc/systemd/system/livemodels-worker.service
[Unit]
Description=LiveModels training worker
After=livemodels-api.service

[Service]
User=livemodels
WorkingDirectory=/opt/livemodels
EnvironmentFile=/etc/livemodels/env
ExecStart=/opt/livemodels/.venv/bin/livemodels worker run
Restart=on-failure
RestartSec=30
# Training holds GPU memory; give it time to exit cleanly.
TimeoutStopSec=300

[Install]
WantedBy=multi-user.target
```

The server warms up (loads weights) before accepting traffic. `/readyz` returns
503 until it is ready, and also if startup failed.

### Reverse proxy

Terminate TLS at a proxy and keep `serve` on localhost. Streaming uses
Server-Sent Events, so disable response buffering:

```nginx
location / {
    proxy_pass http://127.0.0.1:8000;
    proxy_http_version 1.1;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_buffering off;              # required for stream=true
    proxy_read_timeout 300s;
}
```

Set `api.trust_x_forwarded_for: true` only when a trusted proxy sets that header
(rate limiting keys on client IP when no API key is sent).

## 6. Monitoring

### Endpoints

| Endpoint                 | Auth       | Use                                                                     |
| ------------------------ | ---------- | ----------------------------------------------------------------------- |
| `GET /healthz`           | none       | Liveness (process up)                                                   |
| `GET /readyz`            | none       | Readiness: model loaded, DB reachable, no startup error (503 otherwise) |
| `GET /metrics`           | none       | Prometheus text format                                                  |
| `GET /v1/status`         | client key | Version, conversation count, queue size, engine/adapter                 |
| `GET /v1/worker/status`  | client key | Worker state, last cycle summary, queue, manual trigger                 |
| `GET /v1/admin/adapters` | admin key  | Active adapter, engine default, promotion history                       |

### Metrics

| Metric                                                  | Meaning                                         |
| ------------------------------------------------------- | ----------------------------------------------- |
| `livemodels_events_total{event=…}`                      | Counter per internal event (see below)          |
| `livemodels_model_loaded`                               | 1 when weights are loaded                       |
| `livemodels_adapter_active`                             | 1 when a default adapter is loaded              |
| `livemodels_queue_pending`, `livemodels_queue_reserved` | Training queue depth (in-process stack only)    |
| `livemodels_worker_errors`                              | Consecutive worker failures (in-process worker) |
| `livemodels_last_training_timestamp_seconds`            | Unix time of the last successful training       |
| `livemodels_uptime_seconds`                             | Process uptime                                  |

Useful events: `training_cycle_complete`, `training_validation_failed`,
`training_cycle_failed`, `worker_paused_due_to_errors`, `adapter_reloaded`,
`training_example_enqueued`, `training_safety_complete`.

### Suggested alerts

| Alert               | Condition                                                                                                                                         |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Not ready           | `/readyz` non-200 for 2 min                                                                                                                       |
| Worker paused       | `livemodels_events_total{event="worker_paused_due_to_errors"}` increased                                                                          |
| Training stalled    | `time() - livemodels_last_training_timestamp_seconds > 3 × training_interval_hours` while queue > `min_examples_for_training`                     |
| Repeated rejections | `training_validation_failed` increasing with no `training_cycle_complete` for a day: the data or settings make adapters worse; review evaluations |
| Queue growth        | `livemodels_queue_pending` steadily rising: the worker isn't running or can't keep up                                                             |

### Logs

Set `logging.format: json` for one JSON object per line on stderr, with fields
`ts`, `level`, `logger`, `msg` and context such as `event`/`data` for bus
events. Training progress, evaluation summaries and promotions are logged under
`livemodels.events`.

## 7. Routine operations

**Daily (automated):** watch alerts; skim `livemodels train runs` for rejected or failed runs.

**Weekly:**

```bash
livemodels status                         # queue, active adapter, recent runs
livemodels train runs -n 50               # pass/fail trend
livemodels train show <run-id>            # details + evaluation for anything odd
livemodels prefs sync && livemodels prefs review --cluster   # if you use DPO
```

**Promote / roll back manually:**

```bash
livemodels eval --adapter <candidate> --baseline <current>   # compare before promoting
livemodels adapters promote <candidate>                       # servers follow within ~15 s
livemodels adapters rollback                                  # previous adapter
livemodels adapters clear                                     # base model
```

Over HTTP: `POST /v1/admin/adapters/promote {"path": …}` and
`POST /v1/admin/adapters/rollback` (admin key).

**Trigger training now:** `livemodels worker trigger --force` (or
`POST /v1/worker/trigger {"force": true}`). A running worker picks it up on its
next poll.

**Consolidation (monthly or when adapters stop improving):** `livemodels
consolidate merge --lora <active>` → test the merged model → set
`model.model_path` to it → restart → `livemodels adapters clear` so new
adapters train against the new base.

## 8. Backup and restore

State lives in `storage.data_dir`:

- `livemodels.db`
- `loras/` (adapters, holdouts, eval reports, lineage)
- `models/` (merged models)

Back up the database **online** with SQLite's backup API. Don't copy the file
while it's in use, because WAL mode keeps recent writes in `-wal`.

```bash
sqlite3 /var/lib/livemodels/livemodels.db ".backup '/backups/livemodels-$(date +%F).db'"
rsync -a /var/lib/livemodels/loras/ /backups/loras/
```

Restore:

1. Stop the API and worker.
2. Copy the backup to `livemodels.db`, and remove any stale `-wal`/`-shm` files.
3. Restore `loras/`.
4. Run `livemodels doctor`; it flags a promoted adapter whose files are missing.
5. Start the services.

## 9. Upgrades

1. Read `CHANGELOG.md`.
2. Back up (section 8).
3. `git pull && uv sync --locked`.
4. `livemodels config validate <file>`. Legacy keys are migrated with warnings; update the file to silence them.
5. `livemodels init`. This applies additive schema changes and records the schema version (idempotent).
6. `livemodels doctor`, then restart the worker and API.

Adapters are tied to the base model. If you change `model.model_path`, clear
the active adapter (`livemodels adapters clear`) and retrain.

## 10. Data erasure (privacy requests)

```bash
livemodels conversations delete <conversation-id> [...]       # or DELETE /v1/admin/conversations/{id}
```

This removes, in one transaction:

- the conversation and its messages,
- its queued training examples,
- its preference pairs,
- its memory chains.

It also scrubs the conversation from saved adapter holdout files.

**Adapters already trained on that data are not changed.** To remove its
influence from model weights:

1. Roll back to an adapter whose `training_lineage.json` `completed_at` predates the conversation.
2. Or retrain, using `livemodels train sft --since …` or after deleting the data.

Then delete the newer adapter directories. Keep this in mind when promising
deletion timelines.

## 11. Incident playbooks

| Symptom                                 | Diagnosis                                                                                          | Action                                                                                                                                                                                                            |
| --------------------------------------- | -------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `/readyz` 503 with `startup_error`      | Model failed to load (bad path, OOM, missing access token)                                         | Check `journalctl -u livemodels-api`; `livemodels doctor`; fix config/credentials; restart                                                                                                                        |
| `database is locked` errors             | Very long write transactions or a crashed process holding a lock                                   | Ensure only expected processes run (`lsof livemodels.db`); WAL + busy timeout normally prevents this                                                                                                              |
| Worker `paused` (`worker status`)       | `max_retries` consecutive training failures                                                        | `livemodels train runs` → `train show <id>` for the error; fix (often OOM: lower batch size / seq length, enable gradient checkpointing or 4-bit), then restart the worker                                        |
| Every cycle `rejected`                  | The gate fails consistently                                                                        | Read the eval reports. Holdout regressions point at noisy or contradictory data or too high an LR; anchor regressions mean too aggressive training or narrow data. Adjust `training.*` or thresholds deliberately |
| Quality regression reported by users    | A promoted adapter is worse in ways the gate missed                                                | `livemodels adapters rollback` (immediate); add the failing cases to a custom anchor set (`evaluation.anchors`) so the gate catches them next time                                                                |
| Responses ignore the new adapter        | Server pinned with `--lora`, watcher disabled (`api.adapter_watch_seconds: 0`), or adapter missing | `GET /v1/admin/adapters` shows `active` vs `engine_default` vs `pinned`                                                                                                                                           |
| OOM while serving + training on one GPU | Two copies of the model                                                                            | Run the worker at off-peak times (`worker run --once` from a timer), lower `vllm.gpu_memory_utilization`, or use QLoRA                                                                                            |
| Disk filling up                         | Many adapters / merged models                                                                      | Remove old adapter dirs not in `adapters current` history; consolidated models are large                                                                                                                          |
| PII found in training data              | Safety filter disabled or a pattern was missed                                                     | Ensure `filter.enable_safety_filter: true`, `pii_action: redact` or `block`; add `blocked_patterns`; purge affected conversations (section 10) and retrain                                                        |

## 12. Load and capacity testing

```bash
uv run python scripts/load_test_api.py --base-url http://127.0.0.1:8000 --requests 500 --concurrency 32 [--stream]
uv run python scripts/stress_training_queue.py --examples 20000 --batch-size 512
uv run python scripts/run_benchmark_profiles.py --profile single_gpu
```

The Transformers engine serializes generation (one request at a time per
process). Use `model.engine: vllm` for concurrent throughput on CUDA.

## 13. Security checklist

- [ ] `api.require_api_key: true` with keys from the environment; separate `admin_api_keys`
- [ ] `serve` bound to localhost behind a TLS proxy; `allow_origins` restricted
- [ ] `api.rate_limit_enabled: true` (in-process; use the proxy for distributed limits)
- [ ] `model.trust_remote_code: false` unless the model repo is trusted
- [ ] `extensions.*` only reference code you trust (config is code)
- [ ] `filter.enable_safety_filter: true`, `pii_action: redact` (or `block`)
- [ ] `data_dir` owned by the service user, mode 0700; backups encrypted
- [ ] Base model license permits fine-tuning for your use case
