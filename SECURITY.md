# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through
[GitHub security advisories](https://github.com/mattsta/livemodels/security/advisories/new)
rather than public issues. Include a description, reproduction steps, and the
affected version (`livemodels --version`). We aim to acknowledge reports within
a few days.

## Security model

LiveModels is designed to run as a service you operate. Keep these in mind:

- **Config is code.** `extensions.*` specs and entry-point discovery import and
  execute Python, so anyone who can edit the config file or `LIVEMODELS_*`
  environment variables can run code as the service.
- **`model.trust_remote_code`** (default `false`) lets model repositories run
  code at load time. Enable it only for repositories you trust.
- **Authentication is off by default** and the server binds to `127.0.0.1`.
  Before exposing it, set `api.require_api_key`, put keys in the environment,
  use `api.admin_api_keys` for admin endpoints, and terminate TLS at a proxy.
  See [docs/RUNBOOK.md §13](docs/RUNBOOK.md#13-security-checklist).
- **Training data is user data.** PII redaction (`filter.pii_action`) is
  pattern-based and won't catch everything. Treat the data directory as
  sensitive, and use `livemodels conversations delete` for erasure requests.
  Trained adapters may retain information from their training data.
- **Pickle-free weights.** Adapters and merged models are saved with
  safetensors; the policy checkpoint loader uses `torch.load(weights_only=True)`.
