# Extending LiveModels

LiveModels has four plugin points, each with a versioned contract:

| Contract            | Interface                                               | Required methods                                                   | Replaces / adds                                         |
| ------------------- | ------------------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------- |
| `inference_engine`  | `livemodels.inference.engine.InferenceEngine`           | `generate`, `generate_stream`, `load_lora`, `unload_lora`, `close` | The serving backend (e.g. a remote API, llama.cpp, TGI) |
| `quality_filter`    | `livemodels.training.filters.QualityFilter`             | `evaluate`, `filter`, `filter_with_scores`                         | Adds a training-data filter after the built-ins         |
| `training_selector` | `livemodels.training.selection.TrainingExampleSelector` | `select`                                                           | Active-learning selection of queued examples            |
| `policy_engine`     | `livemodels.policy.base.PolicyEngine`                   | `decide`                                                           | [Experimental] the policy layer                         |

List them with `livemodels extensions contracts`.

## Writing a plugin

A plugin is a class (or factory function) that implements the interface. The
loader calls it with **only the keyword arguments its signature accepts** from:

| Contract            | Available constructor kwargs                               |
| ------------------- | ---------------------------------------------------------- |
| `inference_engine`  | `config`, `model_path`, `engine_name`, `engine_override`   |
| `quality_filter`    | `config`, `engine`, `base_filters`                         |
| `training_selector` | `config`, `selection_config`, `engine`, `default_selector` |
| `policy_engine`     | `config`, `base_engine`                                    |

Example quality filter that drops examples mentioning internal hostnames:

```python
# myplugin/filters.py
from livemodels.training.filters import FilterResult, QualityFilter
from livemodels.training.formatter import TrainingExample


class NoInternalHosts(QualityFilter):
    def __init__(self, config=None):
        self.suffix = ".corp.internal"

    def evaluate(self, example: TrainingExample) -> FilterResult:
        if self.suffix in example.prompt or self.suffix in example.completion:
            return FilterResult(passed=False, score=0.0, reason="internal hostname")
        return FilterResult(passed=True, score=1.0)
```

Engine plugins must follow the adapter semantics in
[ARCHITECTURE.md](ARCHITECTURE.md#5-engines-own-their-concurrency-metadata-is-per-request).
They must also be safe to call concurrently; otherwise, return `True` from
`requires_serial_lock()`.

## Enabling a plugin

By module reference:

```yaml
extensions:
  quality_filters:
    - "myplugin.filters:NoInternalHosts"
  inference_engine: "myplugin.engines:RemoteEngine@1.0"
```

Or ship an entry point so users can refer to it by name:

```toml
# your plugin's pyproject.toml
[project.entry-points."livemodels.quality_filter"]
no-internal-hosts = "myplugin.filters:NoInternalHosts"
```

```yaml
extensions:
  quality_filters: ["no-internal-hosts"]
```

The entry-point groups are `livemodels.inference_engine`,
`livemodels.quality_filter`, `livemodels.training_selector` and
`livemodels.policy_engine`. `livemodels extensions discover` lists what is
installed.

> **Security:** a plugin spec imports and runs code. Anyone who can edit the
> config file or set `LIVEMODELS_EXTENSIONS__*` environment variables can run
> code as the LiveModels process. Entry-point discovery
> (`extensions.auto_discover_entry_points`, default on) trusts every installed
> package; turn it off if your environment isn't controlled.

## Versioning

Contracts use `major.minor`. A plugin declaring version `X.Y` is compatible
with contract `A.B` when `X == A` and `Y ≥ B`. The version used is:

1. the one in the spec (`name@1.2`), else
2. the version the plugin registered or advertised, else
3. `extensions.<contract>_version` from config (default `1.0`).

All contracts are currently `1.0`.

## Testing a plugin

Validate a target from the command line:

```bash
livemodels extensions validate --contract quality_filter --target myplugin.filters:NoInternalHosts
```

Or copy a template from `tests/contracts/templates/` into your plugin's test
suite. Each template calls `tests/contracts/harness.py:assert_extension_contract`.
