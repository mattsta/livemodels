# Plugin Contract Test Templates

These templates show the minimal contract tests to add in plugin repositories.

How to use:

1. Copy a template into your plugin repo's `tests/` directory.
2. Replace the placeholder import/class with your plugin implementation.
3. Set `EXTENSION_VERSION` to your plugin's declared contract version.
4. Run `pytest` to verify compatibility.

Templates:

- `policy_contract_template.py`
- `quality_filter_contract_template.py`
- `inference_engine_contract_template.py`
