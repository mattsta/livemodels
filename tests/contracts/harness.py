"""
Reusable contract-test harness helpers for plugin/extension projects.

These helpers intentionally stay dependency-light so they can be copied into
external plugin repositories with minimal changes.
"""

from __future__ import annotations

from livemodels.extensions.contracts import ExtensionValidationResult, validate_extension_target


def assert_extension_contract(
    *,
    contract_name: str,
    target: object,
    extension_version: str = "1.0",
) -> ExtensionValidationResult:
    """
    Validate a target against a LiveModels extension contract and assert pass.
    """
    result = validate_extension_target(
        contract_name=contract_name,
        target=target,
        extension_version=extension_version,
    )
    result.assert_compatible()
    return result
