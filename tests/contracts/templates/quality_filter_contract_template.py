"""
Template: quality-filter extension contract test.

Rename/copy this file to `tests/test_quality_filter_contract.py` in your plugin repo.
"""

from tests.contracts.harness import assert_extension_contract

EXTENSION_VERSION = "1.0"


def test_quality_filter_contract() -> None:
    # Replace the target below with your quality filter implementation.
    from livemodels.training.filters import LengthFilter as TargetFilter

    assert_extension_contract(
        contract_name="quality_filter",
        target=TargetFilter,
        extension_version=EXTENSION_VERSION,
    )
