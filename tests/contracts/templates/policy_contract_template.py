"""
Template: policy extension contract test.

Rename/copy this file to `tests/test_policy_contract.py` in your plugin repo.
"""

from tests.contracts.harness import assert_extension_contract

EXTENSION_VERSION = "1.0"


def test_policy_contract() -> None:
    # Replace the target below with your policy implementation class or object.
    from livemodels.policy.sambear.runtime import SambearPolicy as TargetPolicy

    assert_extension_contract(
        contract_name="policy_engine",
        target=TargetPolicy,
        extension_version=EXTENSION_VERSION,
    )
