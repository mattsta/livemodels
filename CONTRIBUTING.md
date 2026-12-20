# Contributing

Thanks for helping! This project uses [uv](https://docs.astral.sh/uv/). All
automation is plain Python in `scripts/dev.py`; there are no shell scripts or
Makefiles.

## Setup

```bash
git clone https://github.com/mattsta/livemodels && cd livemodels
uv run python scripts/dev.py install    # uv sync + pre-commit hooks
uv run python scripts/dev.py check      # what CI runs
```

`uv run python scripts/dev.py --list` shows every task:

| Task            | What it does                                                                                               |
| --------------- | ---------------------------------------------------------------------------------------------------------- |
| `check`         | lint, format check, mypy (strict), config-docs check, repo hygiene, tests                                  |
| `test`          | Unit + integration tests (no model downloads; ~15 s)                                                       |
| `cov`           | Tests with coverage                                                                                        |
| `e2e`           | Real-model end-to-end test (SmolLM2-135M, ~270 MB download once, ~1–2 min on a laptop)                     |
| `format`        | Auto-fix lint and format                                                                                   |
| `docs-config`   | Regenerate `docs/CONFIGURATION.md` after changing `config.py`                                              |
| `hygiene`       | Fail if databases, weights, runtime state, planning docs, >1 MiB files or local absolute paths are tracked |
| `release-check` | `check` + `e2e` + build + install-the-wheel smoke test: the gate for tagging a release                     |

Tasks can be chained (`scripts/dev.py lint typecheck`) and `--report out.json`
writes a machine-readable summary.

## Expectations for changes

- **Tests:** add or update unit tests for behaviour changes. Run the `e2e` task
  if you touch training, evaluation, rendering, inference engines, adapters or
  consolidation. Those paths depend on real library behaviour that mocks can't
  capture.
- **Types:** `mypy --strict` must pass. Heavy ML libraries are imported inside
  functions so that importing `livemodels` stays fast.
- **Config:** new settings go in `src/livemodels/config.py` with a type,
  constraint and `description`. Then run the `docs-config` task. Sections reject
  unknown keys, so renames need an entry in `LEGACY_RENAMES`.
- **Training data paths:** anything that rewrites example text must use
  `TrainingExample.map_text` so the structured messages stay consistent (and
  get redacted).
- **Automation:** new tooling goes in Python (a `scripts/dev.py` task or a
  script under `scripts/`), not shell.
- **Docs:** only user-facing documentation is committed: the README, `docs/`,
  `STATUS.md` and `CHANGELOG.md` (Unreleased). Keep planning notes and scratch
  material out of git; the `hygiene` task enforces this.

## Commit messages

Use a short imperative subject (what changed), then **Why** and **How** sections:

```text
Add rejection cooldown to the training worker

Why: a rejected batch was retrained immediately and rejected again until
its items hit max_queue_attempts and were discarded.

How: the worker records a cooldown after a gate failure and skips
scheduling until it expires (training.rejection_cooldown_seconds).
```

## Project layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#module-map).
