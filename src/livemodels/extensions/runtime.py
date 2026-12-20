"""
Runtime resolution and loading for extension plugins.
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass
from typing import Any, cast

from livemodels.extensions.contracts import ExtensionValidationResult, validate_extension_target
from livemodels.extensions.registry import (
    ExtensionRegistration,
    discover_entry_point_extensions,
    get_default_extension_registry,
)


@dataclass(frozen=True)
class ResolvedExtension:
    """Resolved extension metadata with loaded target."""

    contract_name: str
    name: str
    target_ref: str
    version: str
    source: str
    registration: ExtensionRegistration | None
    target: object


def _split_spec_version(spec: str, *, default_version: str) -> tuple[str, str]:
    text = str(spec or "").strip()
    if not text:
        raise ValueError("extension spec must be non-empty")
    if "@" not in text:
        return text, default_version
    base, version = text.rsplit("@", 1)
    if not base.strip() or not version.strip():
        return text, default_version
    return base.strip(), version.strip()


def _load_target_from_ref(target_ref: str) -> object:
    module_path, sep, attr_name = str(target_ref).partition(":")
    if not sep or not module_path.strip() or not attr_name.strip():
        raise ValueError("extension target reference must use format 'module.path:attribute'")
    module = importlib.import_module(module_path.strip())
    if not hasattr(module, attr_name.strip()):
        raise ValueError(f"module '{module_path.strip()}' has no attribute '{attr_name.strip()}'")
    return cast(object, getattr(module, attr_name.strip()))


def _call_with_supported_kwargs(target: object, kwargs: dict[str, Any]) -> object:
    if not callable(target):
        raise TypeError("target is not callable")
    signature = inspect.signature(target)
    call_kwargs: dict[str, Any] = {}
    for param_name, parameter in signature.parameters.items():
        if parameter.kind in {
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        }:
            continue
        if param_name in kwargs:
            call_kwargs[param_name] = kwargs[param_name]
    return cast(object, target(**call_kwargs))


def instantiate_extension_target(
    target: object,
    *,
    constructor_kwargs: dict[str, Any] | None = None,
) -> object:
    """
    Instantiate or invoke an extension target.

    Rules:
    - class -> instantiate with filtered kwargs
    - callable factory -> invoke with filtered kwargs
    - object instance -> returned as-is
    """
    kwargs = dict(constructor_kwargs or {})
    if inspect.isclass(target):
        return _call_with_supported_kwargs(target, kwargs)
    if callable(target):
        return _call_with_supported_kwargs(target, kwargs)
    return target


def resolve_extension(
    *,
    contract_name: str,
    spec: str,
    default_version: str = "1.0",
    auto_discover_entry_points: bool = True,
) -> ResolvedExtension:
    """
    Resolve extension from either direct target reference or registry name.
    """
    base_spec, explicit_version = _split_spec_version(spec, default_version="")
    resolved_version = explicit_version or default_version
    if ":" in base_spec:
        target_ref = base_spec
        loaded = _load_target_from_ref(target_ref)
        return ResolvedExtension(
            contract_name=contract_name,
            name=base_spec,
            target_ref=target_ref,
            version=resolved_version,
            source="direct_ref",
            registration=None,
            target=loaded,
        )

    registry = get_default_extension_registry()
    registration = registry.get(contract_name=contract_name, name=base_spec)
    if registration is None and auto_discover_entry_points:
        discover_entry_point_extensions(contract_name=contract_name, overwrite=False)
        registration = registry.get(contract_name=contract_name, name=base_spec)
    if registration is None:
        raise KeyError(
            f"Extension '{base_spec}' not found for contract '{contract_name}'. "
            "Use a direct target ref ('module:attr') or register/discover plugin."
        )

    loaded = _load_target_from_ref(registration.target_ref)
    # Precedence: explicit "name@x.y" in the spec > version the plugin registered > default.
    version = explicit_version or registration.version or default_version
    return ResolvedExtension(
        contract_name=registration.contract_name,
        name=registration.name,
        target_ref=registration.target_ref,
        version=version,
        source=registration.source,
        registration=registration,
        target=loaded,
    )


def load_validated_extension_instance(
    *,
    contract_name: str,
    spec: str,
    default_version: str = "1.0",
    auto_discover_entry_points: bool = True,
    constructor_kwargs: dict[str, Any] | None = None,
) -> tuple[object, ResolvedExtension, ExtensionValidationResult]:
    """
    Resolve, instantiate, and validate an extension target.
    """
    resolved = resolve_extension(
        contract_name=contract_name,
        spec=spec,
        default_version=default_version,
        auto_discover_entry_points=auto_discover_entry_points,
    )
    instance = instantiate_extension_target(
        resolved.target,
        constructor_kwargs=constructor_kwargs,
    )
    validation = validate_extension_target(
        contract_name=contract_name,
        target=instance,
        extension_version=resolved.version,
    )
    validation.assert_compatible()
    return instance, resolved, validation
