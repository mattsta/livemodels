# Status: v0.1.0 checkpoint

This file records what LiveModels can do at this checkpoint, how that was
verified, what was **not** verified, and the milestones that come next. Update
it whenever a release is tagged.

## Release gate

A version is tagged only when `uv run python scripts/dev.py release-check` passes:

| Gate                    | Checks                                                                                  |
| ----------------------- | --------------------------------------------------------------------------------------- |
| `lint`                  | ruff (incl. bugbear, security, async rules) + format                                    |
| `typecheck`             | mypy `--strict` over all of `src/`                                                      |
| `docs-check`            | `docs/CONFIGURATION.md` matches the config models                                       |
| `hygiene`               | no databases, weights, runtime state, planning docs, >1 MiB files or local paths in git |
| `test`                  | unit + integration suite (no model downloads)                                           |
| `e2e`                   | real-model end-to-end suite (SmolLM2-135M)                                              |
| `build` + `wheel-smoke` | sdist/wheel build; wheel installs into a clean venv; CLI runs                           |

## Capability matrix

| Capability                                                                             | State                   | Verified by                                                                              |
| -------------------------------------------------------------------------------------- | ----------------------- | ---------------------------------------------------------------------------------------- |
| Chat CLI with `!good` / `!bad` / `!correct`                                            | Stable                  | unit tests; manual run                                                                   |
| OpenAI-compatible API (chat, streaming, `/v1/models`), feedback endpoint               | Stable                  | unit tests; e2e (TestClient); `livemodels serve` + curl                                  |
| SFT LoRA training (chat-template rendering, completion-only loss)                      | Stable                  | e2e: trains, loss decreases, held-out NLL improves                                       |
| DPO from reviewed preference pairs                                                     | Stable                  | e2e: trains from synced + approved pairs                                                 |
| Evaluation gate (held-out NLL + CI, anchors, smoke), `livemodels eval`                 | Stable                  | unit tests (math, gate, split); e2e reproduces reports                                   |
| Adapter registry: promote / rollback / clear; servers follow promotions                | Stable                  | unit tests; e2e serves the promoted adapter                                              |
| Background worker (leases, gate-before-promote, cooldown, run records)                 | Stable                  | unit tests (promote, reject, release); e2e worker cycle                                  |
| Transformers engine: adapter cache, per-request adapters, base isolation, cancellation | Stable                  | e2e: base output identical after load→unload; path aliasing; stream cancel releases lock |
| Consolidation (fp32 merge + fidelity gates)                                            | Stable                  | e2e: max \|Δlogit\| < 1e-2, 100% top-1 agreement                                         |
| Safety (blocked patterns, policy keywords, PII redaction on all fields)                | Stable                  | unit tests                                                                               |
| Data erasure (`conversations delete`, admin API)                                       | Stable                  | unit tests across all tables + holdout files                                             |
| Ops: `doctor`, `config`, `status`, `/healthz`, `/readyz`, `/metrics`, JSON logs        | Stable                  | unit tests; manual run                                                                   |
| Personas and routing experiments (bandit / split)                                      | Stable                  | unit tests (idempotency, concurrency, ranking)                                           |
| Plugin contracts (engine, filter, selector, policy)                                    | Stable (v1.0 contracts) | unit tests                                                                               |
| Memory chains + replay, policy layer, multi-stream                                     | **Experimental**        | unit tests only; see docs/EXPERIMENTAL.md                                                |
| vLLM engine                                                                            | **Unverified**          | code path only; never executed (no CUDA host)                                            |
| QLoRA (4/8-bit via bitsandbytes)                                                       | **Unverified**          | config validation only; never executed (no CUDA host)                                    |
| Multi-GPU (`device_map="auto"` sharding)                                               | **Unverified**          | never executed                                                                           |

## Validation record (this checkpoint)

| Item                                                | Result                                                                                                                                              |
| --------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Environment                                         | macOS 14.8 on Apple M1 Max (MPS); Python 3.13.18                                                                                                    |
| Library versions                                    | torch 2.9.0, transformers 4.57.3, trl 0.26.2, peft 0.18.0, accelerate 1.12.0, datasets 4.4.2, sqlalchemy 2.0.45, fastapi 0.127.0                    |
| Unit + integration tests                            | 336 passed (Python 3.13 dev env; Python 3.11 from the built wheel)                                                                                  |
| Real-model e2e                                      | 9/9 stages passed (~1 min): init/doctor, SFT + promote, eval, engine isolation, engine aliasing/cancellation, worker cycle, DPO, consolidation, API |
| Example quality signal                              | SFT on a style dataset: held-out NLL −98.7% vs base (95% CI entirely < 0); anchor NLL +22.7%, which the default 10% forgetting gate would reject    |
| Coverage (unit suite, excluding model-backed paths) | ~62% line+branch                                                                                                                                    |
| GitHub Actions                                      | Not yet run: the repository has no remote at this checkpoint                                                                                        |

## Known limitations

- Only SQLite is tested. Experimental memory locking is per process.
- The Transformers engine serializes generation (one request at a time per
  process). Use vLLM for concurrent throughput, once verified.
- Evaluation measures likelihood (fit to accepted answers), not task
  correctness. The built-in anchor set is small and generic.
- Experiment rewards are idempotent and safe within one process, but not
  atomic across processes.
- Schema changes are additive via `livemodels init`; there is no migration
  framework yet.
- Sambear (policy layer) ships without trained weights.
- No license has been chosen yet.

## Next milestones

These are candidates, not commitments:

- **v0.2: Linux/CUDA validation.** Run the e2e suite on a CUDA host. Exercise the
  vLLM engine, QLoRA and bf16 AMP paths, and add a CUDA e2e job. Choose a
  license. Get first green GitHub Actions runs.
- **v0.3: Evaluation depth.** Task-level evaluation harness (exact match / judge
  model) alongside NLL; larger curated anchor sets; DPO preference-accuracy on
  held-out pairs.
- **v0.4: Scale and durability.** Migration framework (Alembic); cross-process
  locking or Postgres support; container image; multi-replica serving guidance.
- **Experimental features:** train or remove the Sambear policy; replace
  multi-stream diversity selection with a quality scorer; decide whether memory
  replay graduates to stable.
