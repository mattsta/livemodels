"""
Template: inference-engine extension contract test.

Rename/copy this file to `tests/test_inference_engine_contract.py` in your plugin repo.
"""

from tests.contracts.harness import assert_extension_contract

EXTENSION_VERSION = "1.0"


def test_inference_engine_contract() -> None:
    # Replace with your custom engine class or object.
    from livemodels.inference.transformers_engine import TransformersEngine as TargetEngine

    assert_extension_contract(
        contract_name="inference_engine",
        target=TargetEngine,
        extension_version=EXTENSION_VERSION,
    )
