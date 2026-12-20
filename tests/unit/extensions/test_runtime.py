"""Tests for extension runtime resolution and loading."""

from __future__ import annotations

import pytest

from livemodels.extensions.registry import get_default_extension_registry, register_extension
from livemodels.extensions.runtime import load_validated_extension_instance
from livemodels.training.filters import FilterResult
from livemodels.training.formatter import TrainingExample


class _TestFilter:
    def __init__(self, marker: str = "default") -> None:
        self.marker = marker

    def evaluate(self, example: TrainingExample) -> FilterResult:
        _ = example
        return FilterResult(passed=True, score=1.0)

    def filter(self, examples: list[TrainingExample]) -> list[TrainingExample]:
        return list(examples)

    def filter_with_scores(
        self,
        examples: list[TrainingExample],
    ) -> list[tuple[TrainingExample, FilterResult]]:
        return [(example, self.evaluate(example)) for example in examples]


@pytest.fixture(autouse=True)
def _clear_default_registry() -> None:
    registry = get_default_extension_registry()
    registry.clear()
    yield
    registry.clear()


def test_runtime_loads_direct_ref_extension_and_filters_kwargs() -> None:
    instance, resolved, validation = load_validated_extension_instance(
        contract_name="quality_filter",
        spec="tests.unit.extensions.test_runtime:_TestFilter",
        constructor_kwargs={"marker": "loaded", "unused": "ignored"},
        auto_discover_entry_points=False,
    )

    assert instance.__class__.__name__ == "_TestFilter"
    assert instance.__class__.__module__ == "tests.unit.extensions.test_runtime"
    assert instance.marker == "loaded"
    assert resolved.source == "direct_ref"
    assert validation.compatible is True


def test_runtime_loads_extension_by_registered_name() -> None:
    register_extension(
        contract_name="quality_filter",
        name="named-filter",
        target_ref="tests.unit.extensions.test_runtime:_TestFilter",
        version="1.0",
        source="test",
    )

    instance, resolved, validation = load_validated_extension_instance(
        contract_name="quality_filter",
        spec="named-filter",
        auto_discover_entry_points=False,
    )

    assert instance.__class__.__name__ == "_TestFilter"
    assert instance.__class__.__module__ == "tests.unit.extensions.test_runtime"
    assert resolved.registration is not None
    assert resolved.registration.name == "named-filter"
    assert resolved.registration.source == "test"
    assert validation.compatible is True


def test_runtime_missing_registration_raises_key_error() -> None:
    with pytest.raises(KeyError, match="not found"):
        load_validated_extension_instance(
            contract_name="quality_filter",
            spec="missing-filter",
            auto_discover_entry_points=False,
        )
