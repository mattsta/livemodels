"""
Personality management CLI commands.

These commands are intentionally lightweight: they help operators and users
inspect which system prompts are available, and what they do, without needing
to dig through source code or config files.
"""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from livemodels.personality.registry import PersonalityRegistry

console = Console()


@click.group()
def persona() -> None:
    """Inspect and manage personalities (system prompt packages)."""


def _load_registry(persona_file: Path | None) -> PersonalityRegistry:
    registry = PersonalityRegistry.builtins()
    if persona_file:
        registry = registry.merged(PersonalityRegistry.from_yaml(persona_file))
    return registry


@persona.command("list")
@click.option(
    "--persona-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="YAML file containing additional personality definitions",
)
def persona_list(persona_file: Path | None) -> None:
    """List available personalities."""
    registry = _load_registry(persona_file)
    table = Table(title="Personalities")
    table.add_column("Name", style="cyan")
    table.add_column("Description", style="white")
    for name in registry.list_names():
        personality = registry.get(name)
        table.add_row(personality.name, personality.description)
    console.print(table)


@persona.command("show")
@click.argument("name")
@click.option(
    "--persona-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="YAML file containing additional personality definitions",
)
def persona_show(name: str, persona_file: Path | None) -> None:
    """Show a personality's system prompt and generation overrides."""
    registry = _load_registry(persona_file)
    try:
        personality = registry.get(name)
    except KeyError as exc:
        console.print(f"[red]Unknown personality:[/red] {name}")
        console.print(f"[dim]Available: {', '.join(registry.list_names())}[/dim]")
        raise SystemExit(1) from exc

    header = f"[bold]{personality.name}[/bold]\n{personality.description}"
    console.print(Panel.fit(header))

    if personality.system_prompt:
        console.print("[bold]System prompt:[/bold]")
        console.print(personality.system_prompt)
        console.print()
    else:
        console.print("[dim]No system prompt (default behavior).[/dim]\n")

    overrides = personality.generation
    overrides_table = Table(title="Generation Overrides")
    overrides_table.add_column("Key", style="cyan")
    overrides_table.add_column("Value", style="white")
    overrides_table.add_row("temperature", str(overrides.temperature))
    overrides_table.add_row("top_p", str(overrides.top_p))
    overrides_table.add_row("top_k", str(overrides.top_k))
    overrides_table.add_row("max_tokens", str(overrides.max_tokens))
    overrides_table.add_row("stop_sequences", str(overrides.stop_sequences))
    console.print(overrides_table)
