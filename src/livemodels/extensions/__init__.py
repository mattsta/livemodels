"""Extension contract registry and validation helpers."""

from livemodels.extensions.contracts import (
    EXTENSION_CONTRACTS,
    ExtensionContract,
    ExtensionValidationResult,
    VersionCompatibility,
    check_contract_version_compatibility,
    get_extension_contract,
    list_extension_contracts,
    parse_contract_version,
    validate_extension_target,
)
from livemodels.extensions.registry import (
    ENTRY_POINT_GROUPS,
    ExtensionRegistration,
    discover_entry_point_extensions,
    get_default_extension_registry,
    list_registered_extensions,
    register_extension,
)
from livemodels.extensions.runtime import (
    ResolvedExtension,
    instantiate_extension_target,
    load_validated_extension_instance,
    resolve_extension,
)

__all__ = [
    "ENTRY_POINT_GROUPS",
    "EXTENSION_CONTRACTS",
    "ExtensionContract",
    "ExtensionRegistration",
    "ExtensionValidationResult",
    "ResolvedExtension",
    "VersionCompatibility",
    "check_contract_version_compatibility",
    "discover_entry_point_extensions",
    "get_default_extension_registry",
    "get_extension_contract",
    "instantiate_extension_target",
    "list_extension_contracts",
    "list_registered_extensions",
    "load_validated_extension_instance",
    "parse_contract_version",
    "register_extension",
    "resolve_extension",
    "validate_extension_target",
]
