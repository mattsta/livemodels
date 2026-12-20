"""
Extension contracts CLI.
"""

from __future__ import annotations

import importlib
import json
from typing import Any

import click
from rich.console import Console
from rich.table import Table

from livemodels.extensions.contracts import list_extension_contracts, validate_extension_target
from livemodels.extensions.registry import (
    ExtensionRegistration,
    discover_entry_point_extensions,
    list_registered_extensions,
    register_extension,
)

console = Console()
CONTRACT_CHOICES = ["inference_engine", "policy_engine", "quality_filter", "training_selector"]


@click.group()
def extensions() -> None:
    """Inspect extension contracts and validate plugin compatibility."""


def _load_target(dotted: str) -> object:
    """
    Load a class/object from `module.path:attribute`.
    """
    module_path, sep, attr_name = dotted.partition(":")
    if not sep or not module_path.strip() or not attr_name.strip():
        raise ValueError("target must use format 'module.path:attribute'")
    module = importlib.import_module(module_path.strip())
    if not hasattr(module, attr_name.strip()):
        raise ValueError(f"module '{module_path}' has no attribute '{attr_name.strip()}'")
    return getattr(module, attr_name.strip())


@extensions.command("contracts")
@click.option("--json", "as_json", is_flag=True, help="Print contracts as JSON.")
def list_contracts(as_json: bool) -> None:
    """List all supported extension contracts."""
    contracts = list_extension_contracts()
    if as_json:
        payload: list[dict[str, Any]] = [
            {
                "name": contract.name,
                "interface_path": contract.interface_path,
                "version": contract.version,
                "description": contract.description,
                "required_methods": list(contract.required_methods),
                "required_async_methods": list(contract.required_async_methods),
                "required_attributes": list(contract.required_attributes),
            }
            for contract in contracts
        ]
        console.print_json(json.dumps(payload, indent=2))
        return

    table = Table(title="Extension Contracts")
    table.add_column("Contract", style="cyan")
    table.add_column("Version", style="magenta")
    table.add_column("Interface", style="white")
    table.add_column("Required", style="green")
    table.add_column("Description", style="white")

    for contract in contracts:
        required = list(contract.required_methods)
        required.extend(contract.required_attributes)
        table.add_row(
            contract.name,
            contract.version,
            contract.interface_path,
            ", ".join(required) if required else "-",
            contract.description,
        )

    console.print(table)


def _registration_payload(registration: ExtensionRegistration) -> dict[str, Any]:
    return {
        "contract_name": registration.contract_name,
        "name": registration.name,
        "target_ref": registration.target_ref,
        "version": registration.version,
        "source": registration.source,
    }


@extensions.command("registry")
@click.option(
    "--contract",
    "contract_name",
    type=click.Choice(CONTRACT_CHOICES, case_sensitive=False),
    default=None,
    help="Optional contract filter.",
)
@click.option("--json", "as_json", is_flag=True, help="Print registered extensions as JSON.")
def list_registry(contract_name: str | None, as_json: bool) -> None:
    """List currently registered/discovered extensions."""
    registrations = list_registered_extensions(contract_name=contract_name)

    if as_json:
        console.print_json(
            json.dumps([_registration_payload(item) for item in registrations], indent=2)
        )
        return

    if not registrations:
        console.print("No extensions registered.")
        return

    table = Table(title="Registered Extensions")
    table.add_column("Contract", style="cyan")
    table.add_column("Name", style="magenta")
    table.add_column("Version", style="green")
    table.add_column("Target", style="white")
    table.add_column("Source", style="yellow")
    for item in registrations:
        table.add_row(
            item.contract_name,
            item.name,
            item.version,
            item.target_ref,
            item.source,
        )
    console.print(table)


@extensions.command("discover")
@click.option(
    "--contract",
    "contract_name",
    type=click.Choice(CONTRACT_CHOICES, case_sensitive=False),
    default=None,
    help="Optional contract filter.",
)
@click.option(
    "--overwrite/--no-overwrite",
    default=False,
    show_default=True,
    help="Overwrite existing registrations with discovered entry points.",
)
@click.option("--json", "as_json", is_flag=True, help="Print discovered extensions as JSON.")
def discover_registry(
    contract_name: str | None,
    overwrite: bool,
    as_json: bool,
) -> None:
    """Discover entry-point extensions and register them in-process."""
    discovered = discover_entry_point_extensions(
        contract_name=contract_name,
        overwrite=overwrite,
    )

    if as_json:
        console.print_json(
            json.dumps([_registration_payload(item) for item in discovered], indent=2)
        )
        return

    if not discovered:
        console.print("No entry-point extensions discovered.")
        return

    table = Table(title="Discovered Extensions")
    table.add_column("Contract", style="cyan")
    table.add_column("Name", style="magenta")
    table.add_column("Version", style="green")
    table.add_column("Target", style="white")
    table.add_column("Source", style="yellow")
    for item in discovered:
        table.add_row(
            item.contract_name,
            item.name,
            item.version,
            item.target_ref,
            item.source,
        )
    console.print(table)


@extensions.command("register")
@click.option(
    "--contract",
    "contract_name",
    type=click.Choice(CONTRACT_CHOICES, case_sensitive=False),
    required=True,
    help="Contract name for this extension target.",
)
@click.option("--name", required=True, help="Registry name used to resolve this extension.")
@click.option(
    "--target",
    "target_ref",
    required=True,
    help="Target in format 'module.path:attribute'.",
)
@click.option(
    "--version",
    default="1.0",
    show_default=True,
    help="Declared extension contract version.",
)
@click.option(
    "--source",
    default="manual",
    show_default=True,
    help="Registration source annotation.",
)
@click.option(
    "--overwrite/--no-overwrite",
    default=True,
    show_default=True,
    help="Overwrite any existing registration with the same name/contract.",
)
@click.option("--json", "as_json", is_flag=True, help="Print registration payload as JSON.")
def register_registry(
    contract_name: str,
    name: str,
    target_ref: str,
    version: str,
    source: str,
    overwrite: bool,
    as_json: bool,
) -> None:
    """Register one extension target into the in-process registry."""
    registration = register_extension(
        contract_name=contract_name,
        name=name,
        target_ref=target_ref,
        version=version,
        source=source,
        overwrite=overwrite,
    )

    payload = _registration_payload(registration)
    if as_json:
        console.print_json(json.dumps(payload, indent=2))
        return

    console.print(
        "Registered extension "
        f"[cyan]{registration.contract_name}[/cyan]/[magenta]{registration.name}[/magenta] "
        f"-> {registration.target_ref} (v{registration.version}, {registration.source})"
    )


@extensions.command("validate")
@click.option(
    "--contract",
    "contract_name",
    type=click.Choice(CONTRACT_CHOICES, case_sensitive=False),
    required=True,
    help="Contract name to validate against.",
)
@click.option(
    "--target",
    required=True,
    help="Target in format 'module.path:attribute' (class or instance object).",
)
@click.option(
    "--extension-version",
    default="1.0",
    show_default=True,
    help="Declared plugin contract version (major.minor).",
)
@click.option("--json", "as_json", is_flag=True, help="Print validation result as JSON.")
def validate_contract(
    contract_name: str,
    target: str,
    extension_version: str,
    as_json: bool,
) -> None:
    """Validate a plugin target against a LiveModels extension contract."""
    try:
        loaded = _load_target(target)
    except Exception as exc:
        console.print(f"[red]Failed to load target:[/red] {exc}")
        raise SystemExit(1) from exc

    result = validate_extension_target(
        contract_name=contract_name,
        target=loaded,
        extension_version=extension_version,
    )

    payload = {
        "contract_name": result.contract_name,
        "contract_version": result.contract_version,
        "extension_version": result.extension_version,
        "compatible": result.compatible,
        "missing_methods": list(result.missing_methods),
        "missing_async_methods": list(result.missing_async_methods),
        "missing_attributes": list(result.missing_attributes),
        "errors": list(result.errors),
    }
    if as_json:
        console.print_json(json.dumps(payload, indent=2))
        if not result.compatible:
            raise SystemExit(1)
        return

    status = "[green]compatible[/green]" if result.compatible else "[red]incompatible[/red]"
    console.print(
        f"Contract {result.contract_name} v{result.contract_version} vs "
        f"extension v{result.extension_version}: {status}"
    )
    if result.errors:
        for err in result.errors:
            console.print(f"  - {err}")
    if not result.compatible:
        raise SystemExit(1)
