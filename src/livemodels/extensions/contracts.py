"""
Extension contract registry and compatibility validation.

This module defines stable extension points and their contract versions so
plugin authors can build against explicit interfaces with compatibility checks.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import cast

_VERSION_PARTS = 2


@dataclass(frozen=True)
class ExtensionContract:
    """Contract metadata for an extension point."""

    name: str
    interface_path: str
    version: str
    description: str
    required_methods: tuple[str, ...] = field(default_factory=tuple)
    required_async_methods: tuple[str, ...] = field(default_factory=tuple)
    required_attributes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class VersionCompatibility:
    """Version compatibility result."""

    compatible: bool
    contract_version: str
    extension_version: str
    reason: str


@dataclass(frozen=True)
class ExtensionValidationResult:
    """Validation result for an extension implementation."""

    contract_name: str
    contract_version: str
    extension_version: str
    compatible: bool
    missing_methods: tuple[str, ...] = field(default_factory=tuple)
    missing_async_methods: tuple[str, ...] = field(default_factory=tuple)
    missing_attributes: tuple[str, ...] = field(default_factory=tuple)
    errors: tuple[str, ...] = field(default_factory=tuple)

    def assert_compatible(self) -> None:
        """Raise ValueError when contract validation fails."""
        if self.compatible:
            return
        details: list[str] = []
        if self.missing_methods:
            details.append(f"missing methods: {', '.join(self.missing_methods)}")
        if self.missing_async_methods:
            details.append(f"missing async methods: {', '.join(self.missing_async_methods)}")
        if self.missing_attributes:
            details.append(f"missing attributes: {', '.join(self.missing_attributes)}")
        if self.errors:
            details.append(f"errors: {', '.join(self.errors)}")
        detail_text = "; ".join(details) if details else "unknown contract validation error"
        raise ValueError(
            f"Extension is incompatible with contract '{self.contract_name}' "
            f"v{self.contract_version}: {detail_text}"
        )


EXTENSION_CONTRACTS: dict[str, ExtensionContract] = {
    "inference_engine": ExtensionContract(
        name="inference_engine",
        interface_path="livemodels.inference.engine.InferenceEngine",
        version="1.0",
        description="Inference backend used by API and CLI generation paths.",
        required_methods=("generate", "generate_stream", "load_lora", "unload_lora", "close"),
        required_async_methods=("generate", "generate_stream", "load_lora", "unload_lora", "close"),
        required_attributes=("current_lora",),
    ),
    "policy_engine": ExtensionContract(
        name="policy_engine",
        interface_path="livemodels.policy.base.PolicyEngine",
        version="1.0",
        description="Policy decision engine that governs speak/think/clarify/wait behavior.",
        required_methods=("decide",),
        required_async_methods=("decide",),
    ),
    "quality_filter": ExtensionContract(
        name="quality_filter",
        interface_path="livemodels.training.filters.QualityFilter",
        version="1.0",
        description="Training example quality filter used by filter pipelines.",
        required_methods=("evaluate", "filter", "filter_with_scores"),
    ),
    "training_selector": ExtensionContract(
        name="training_selector",
        interface_path="livemodels.training.selection.TrainingExampleSelector",
        version="1.0",
        description="Selector used for active-learning sample prioritization.",
        required_methods=("select",),
    ),
}


def parse_contract_version(version: str) -> tuple[int, int]:
    """
    Parse a `major.minor` contract version string.

    Raises:
        ValueError: If the version format is invalid.
    """
    text = str(version or "").strip()
    parts = text.split(".")
    if len(parts) != _VERSION_PARTS:
        raise ValueError("contract versions must use 'major.minor' format")
    try:
        major = int(parts[0])
        minor = int(parts[1])
    except ValueError as exc:  # pragma: no cover - defensive
        raise ValueError("contract versions must use numeric major/minor values") from exc
    if major < 0 or minor < 0:
        raise ValueError("contract versions must be non-negative")
    return major, minor


def check_contract_version_compatibility(
    *,
    contract_version: str,
    extension_version: str,
) -> VersionCompatibility:
    """
    Check extension compatibility against a contract version.

    Rule:
    - major must match exactly
    - extension minor must be >= contract minor
    """
    contract_major, contract_minor = parse_contract_version(contract_version)
    extension_major, extension_minor = parse_contract_version(extension_version)

    if extension_major != contract_major:
        return VersionCompatibility(
            compatible=False,
            contract_version=contract_version,
            extension_version=extension_version,
            reason=f"major mismatch: contract={contract_major}, extension={extension_major}",
        )

    if extension_minor < contract_minor:
        return VersionCompatibility(
            compatible=False,
            contract_version=contract_version,
            extension_version=extension_version,
            reason=f"extension minor {extension_minor} is below required {contract_minor}",
        )

    return VersionCompatibility(
        compatible=True,
        contract_version=contract_version,
        extension_version=extension_version,
        reason="compatible",
    )


def get_extension_contract(contract_name: str) -> ExtensionContract:
    """Get a contract by name."""
    name = str(contract_name or "").strip().lower()
    contract = EXTENSION_CONTRACTS.get(name)
    if contract is None:
        supported = ", ".join(sorted(EXTENSION_CONTRACTS))
        raise KeyError(f"Unknown extension contract: {contract_name!r}. Supported: {supported}")
    return contract


def _resolve_attribute(target: object, name: str) -> object | None:
    try:
        return cast(object, getattr(target, name))
    except Exception:  # pragma: no cover - defensive
        return None


def _has_attribute(target: object, name: str) -> bool:
    try:
        getattr(target, name)
    except AttributeError:
        return False
    except Exception:  # pragma: no cover - defensive
        return False
    return True


def _is_async_callable(target: object, method_name: str) -> bool:
    # `inspect.iscoroutinefunction` can be false for wrappers; checking both
    # the bound attribute and the class attribute catches common plugin styles.
    attr = _resolve_attribute(target, method_name)
    if attr is not None and (inspect.iscoroutinefunction(attr) or inspect.isasyncgenfunction(attr)):
        return True
    cls_attr = _resolve_attribute(type(target), method_name)
    return bool(
        cls_attr is not None
        and (inspect.iscoroutinefunction(cls_attr) or inspect.isasyncgenfunction(cls_attr))
    )


def validate_extension_target(
    *,
    contract_name: str,
    target: object,
    extension_version: str,
) -> ExtensionValidationResult:
    """
    Validate an extension target against a contract.

    The `target` can be either an instance or a class.
    """
    contract = get_extension_contract(contract_name)
    version_result = check_contract_version_compatibility(
        contract_version=contract.version,
        extension_version=extension_version,
    )

    missing_methods = tuple(
        name for name in contract.required_methods if not callable(_resolve_attribute(target, name))
    )
    missing_async = tuple(
        name
        for name in contract.required_async_methods
        if not callable(_resolve_attribute(target, name)) or not _is_async_callable(target, name)
    )
    missing_attributes = tuple(
        name for name in contract.required_attributes if not _has_attribute(target, name)
    )

    errors: list[str] = []
    if not version_result.compatible:
        errors.append(version_result.reason)
    if missing_methods:
        errors.append(f"required methods missing: {', '.join(missing_methods)}")
    if missing_async:
        errors.append(f"required async methods missing: {', '.join(missing_async)}")
    if missing_attributes:
        errors.append(f"required attributes missing: {', '.join(missing_attributes)}")

    return ExtensionValidationResult(
        contract_name=contract.name,
        contract_version=contract.version,
        extension_version=extension_version,
        compatible=not errors,
        missing_methods=missing_methods,
        missing_async_methods=missing_async,
        missing_attributes=missing_attributes,
        errors=tuple(errors),
    )


def list_extension_contracts() -> list[ExtensionContract]:
    """List all known extension contracts sorted by name."""
    return [EXTENSION_CONTRACTS[key] for key in sorted(EXTENSION_CONTRACTS)]
