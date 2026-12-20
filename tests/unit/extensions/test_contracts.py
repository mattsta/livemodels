"""Tests for extension contract versioning and validation."""

from __future__ import annotations

import pytest

from livemodels.extensions.contracts import (
    check_contract_version_compatibility,
    parse_contract_version,
    validate_extension_target,
)
from livemodels.policy.embedding import HashEmbeddingProvider
from livemodels.policy.sambear.model import SambearModelConfig
from livemodels.policy.sambear.runtime import SambearPolicy, SambearPolicyConfig
from livemodels.training.filters import LengthFilter


class _MinimalInferenceEngine:
    async def generate(self, messages, config=None):
        _ = messages
        _ = config
        return None

    async def generate_stream(self, messages, config=None):
        _ = messages
        _ = config
        if False:
            yield ""  # pragma: no cover

    async def load_lora(self, lora_path: str) -> None:
        _ = lora_path

    async def unload_lora(self) -> None:
        return None

    @property
    def current_lora(self) -> str | None:
        return None

    async def close(self) -> None:
        return None


class _BrokenPolicy:
    def decide(self, messages):
        _ = messages
        return None


def test_parse_contract_version() -> None:
    assert parse_contract_version("1.0") == (1, 0)
    assert parse_contract_version("12.34") == (12, 34)

    with pytest.raises(ValueError):
        parse_contract_version("1")

    with pytest.raises(ValueError):
        parse_contract_version("x.y")


def test_check_contract_version_compatibility() -> None:
    good = check_contract_version_compatibility(contract_version="1.0", extension_version="1.2")
    assert good.compatible is True

    bad_major = check_contract_version_compatibility(
        contract_version="1.0",
        extension_version="2.0",
    )
    assert bad_major.compatible is False

    bad_minor = check_contract_version_compatibility(
        contract_version="1.2",
        extension_version="1.1",
    )
    assert bad_minor.compatible is False


def test_validate_extension_target_for_inference_contract() -> None:
    result = validate_extension_target(
        contract_name="inference_engine",
        target=_MinimalInferenceEngine(),
        extension_version="1.0",
    )
    assert result.compatible is True


def test_validate_extension_target_detects_missing_async_contract() -> None:
    result = validate_extension_target(
        contract_name="policy_engine",
        target=_BrokenPolicy(),
        extension_version="1.0",
    )
    assert result.compatible is False
    assert "decide" in result.missing_async_methods


@pytest.mark.asyncio
async def test_validate_extension_target_with_real_policy_impl() -> None:
    policy = SambearPolicy(
        embedding_provider=HashEmbeddingProvider(dim=16),
        model_config=SambearModelConfig(embed_dim=16, hidden_dim=16, attention_heads=4),
        policy_config=SambearPolicyConfig(num_streams=2),
    )
    result = validate_extension_target(
        contract_name="policy_engine",
        target=policy,
        extension_version="1.0",
    )
    assert result.compatible is True


def test_validate_quality_filter_contract() -> None:
    result = validate_extension_target(
        contract_name="quality_filter",
        target=LengthFilter(),
        extension_version="1.0",
    )
    assert result.compatible is True
