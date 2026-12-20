"""
Extension registry with entry-point discovery support.
"""

from __future__ import annotations

import builtins
from dataclasses import dataclass
from importlib.metadata import EntryPoint, entry_points

ENTRY_POINT_GROUPS: dict[str, str] = {
    "inference_engine": "livemodels.inference_engine",
    "policy_engine": "livemodels.policy_engine",
    "quality_filter": "livemodels.quality_filter",
    "training_selector": "livemodels.training_selector",
}


@dataclass(frozen=True)
class ExtensionRegistration:
    """Registered extension target."""

    contract_name: str
    name: str
    target_ref: str
    version: str = "1.0"
    source: str = "runtime"


def _normalize_name(value: str) -> str:
    return str(value or "").strip().lower()


def _parse_versioned_name(name: str) -> tuple[str, str | None]:
    text = str(name or "").strip()
    if "@" not in text:
        return text, None
    candidate_name, candidate_version = text.rsplit("@", 1)
    if not candidate_name.strip() or not candidate_version.strip():
        return text, None
    return candidate_name.strip(), candidate_version.strip()


class ExtensionRegistry:
    """In-memory extension registration index."""

    def __init__(self) -> None:
        self._registrations: dict[tuple[str, str], ExtensionRegistration] = {}

    def register(
        self,
        *,
        contract_name: str,
        name: str,
        target_ref: str,
        version: str = "1.0",
        source: str = "runtime",
        overwrite: bool = True,
    ) -> ExtensionRegistration:
        contract = _normalize_name(contract_name)
        normalized_name = _normalize_name(name)
        if not contract:
            raise ValueError("contract_name must be non-empty")
        if not normalized_name:
            raise ValueError("name must be non-empty")
        if ":" not in str(target_ref):
            raise ValueError("target_ref must use format 'module.path:attribute'")

        key = (contract, normalized_name)
        if key in self._registrations and not overwrite:
            return self._registrations[key]

        registration = ExtensionRegistration(
            contract_name=contract,
            name=normalized_name,
            target_ref=str(target_ref).strip(),
            version=str(version).strip() or "1.0",
            source=str(source).strip() or "runtime",
        )
        self._registrations[key] = registration
        return registration

    def get(self, *, contract_name: str, name: str) -> ExtensionRegistration | None:
        key = (_normalize_name(contract_name), _normalize_name(name))
        return self._registrations.get(key)

    def list(self, *, contract_name: str | None = None) -> list[ExtensionRegistration]:
        if contract_name is None:
            values = list(self._registrations.values())
        else:
            contract = _normalize_name(contract_name)
            values = [
                value for value in self._registrations.values() if value.contract_name == contract
            ]
        return sorted(values, key=lambda item: (item.contract_name, item.name))

    def clear(self) -> None:
        self._registrations.clear()

    def discover_from_entry_points(
        self,
        *,
        contract_name: str | None = None,
        overwrite: bool = False,
    ) -> builtins.list[ExtensionRegistration]:
        contracts = [contract_name] if contract_name else sorted(ENTRY_POINT_GROUPS.keys())
        discovered: builtins.list[ExtensionRegistration] = []

        available = entry_points()
        for contract in contracts:
            normalized = _normalize_name(contract or "")
            group = ENTRY_POINT_GROUPS.get(normalized)
            if group is None:
                continue

            if hasattr(available, "select"):
                group_entries = list(available.select(group=group))
            else:  # pragma: no cover - compatibility fallback
                group_entries = list(available.get(group, []))

            for item in group_entries:
                assert isinstance(item, EntryPoint)
                name, version = _parse_versioned_name(item.name)
                registration = self.register(
                    contract_name=normalized,
                    name=name,
                    target_ref=item.value,
                    version=version or "1.0",
                    source=f"entry_point:{group}",
                    overwrite=overwrite,
                )
                discovered.append(registration)

        return sorted(discovered, key=lambda item: (item.contract_name, item.name))


_DEFAULT_REGISTRY = ExtensionRegistry()


def get_default_extension_registry() -> ExtensionRegistry:
    """Get process-wide default extension registry."""
    return _DEFAULT_REGISTRY


def register_extension(
    *,
    contract_name: str,
    name: str,
    target_ref: str,
    version: str = "1.0",
    source: str = "runtime",
    overwrite: bool = True,
) -> ExtensionRegistration:
    """Register an extension in the default registry."""
    return _DEFAULT_REGISTRY.register(
        contract_name=contract_name,
        name=name,
        target_ref=target_ref,
        version=version,
        source=source,
        overwrite=overwrite,
    )


def discover_entry_point_extensions(
    *,
    contract_name: str | None = None,
    overwrite: bool = False,
) -> list[ExtensionRegistration]:
    """Discover entry-point extensions into the default registry."""
    return _DEFAULT_REGISTRY.discover_from_entry_points(
        contract_name=contract_name,
        overwrite=overwrite,
    )


def list_registered_extensions(*, contract_name: str | None = None) -> list[ExtensionRegistration]:
    """List extensions from the default registry."""
    return _DEFAULT_REGISTRY.list(contract_name=contract_name)
