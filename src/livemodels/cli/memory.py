"""
Memory inspection commands.

Provides tools to list, show, export, and delete memory chains.
"""

from __future__ import annotations

import json
from pathlib import Path

import anyio
import click
from rich.console import Console
from rich.table import Table

from livemodels.cli.common import confirm as shared_confirm
from livemodels.cli.common import run_async
from livemodels.memory.store import SQLiteMemoryStore

console = Console()


@click.group()
def memory() -> None:
    """Inspect and export memory chains."""


@memory.command("list")
@click.option("--limit", type=int, default=20, show_default=True)
@click.option(
    "--order",
    type=click.Choice(
        ["updated_desc", "updated_asc", "created_desc", "created_asc"], case_sensitive=False
    ),
    default="updated_desc",
    show_default=True,
    help="Ordering for memory chains.",
)
@click.pass_context
def list_chains(ctx: click.Context, limit: int, order: str) -> None:
    """List stored memory chains."""

    async def _list() -> None:
        store = SQLiteMemoryStore(str(ctx.obj["config"].storage.db_url))
        await store.initialize()
        try:
            chains = await store.list_chains(limit=limit, order=order)
        finally:
            await store.close()
        if not chains:
            console.print("[yellow]No memory chains found.[/yellow]")
            return

        table = Table(title="Memory Chains")
        table.add_column("Conversation", style="cyan")
        table.add_column("Blocks", style="magenta", justify="right")
        table.add_column("Tokens", style="magenta", justify="right")
        table.add_column("Updated", style="yellow")
        table.add_column("Created", style="white")

        for chain in chains:
            table.add_row(
                chain.conversation_id,
                str(chain.total_blocks),
                str(chain.total_tokens),
                chain.updated_at.strftime("%Y-%m-%d %H:%M"),
                chain.created_at.strftime("%Y-%m-%d %H:%M"),
            )

        console.print(table)

    run_async(_list())


@memory.command("show")
@click.argument("conversation_id")
@click.option("--json", "as_json", is_flag=True, help="Print full JSON chain state.")
@click.pass_context
def show_chain(ctx: click.Context, conversation_id: str, as_json: bool) -> None:
    """Show a memory chain for a conversation."""

    async def _show() -> None:
        store = SQLiteMemoryStore(str(ctx.obj["config"].storage.db_url))
        await store.initialize()
        chain = await store.get_chain(conversation_id)
        if chain is None:
            console.print(f"[red]No memory chain found for {conversation_id}.[/red]")
            return

        if as_json:
            console.print_json(json.dumps(chain.to_dict(), indent=2))
            return

        console.print(f"[bold]Conversation:[/bold] {chain.conversation_id}")
        console.print(f"[bold]Blocks:[/bold] {chain.total_blocks()}")
        console.print(f"[bold]Tokens:[/bold] {chain.total_tokens()}")
        console.print(f"[bold]Updated:[/bold] {chain.updated_at.strftime('%Y-%m-%d %H:%M')}")

        if chain.active.messages:
            console.print(
                f"[bold]Active Messages:[/bold] {len(chain.active.messages)} "
                f"(tokens: {chain.active.tokens_processed})"
            )

        if chain.historical_blocks:
            table = Table(title="Historical Blocks")
            table.add_column("Block", style="cyan")
            table.add_column("Tokens", style="magenta", justify="right")
            table.add_column("Consolidated", style="green")
            table.add_column("Sealed", style="yellow")
            table.add_column("Messages", style="white", justify="right")

            for block in chain.historical_blocks:
                table.add_row(
                    block.block_id[:8] + "...",
                    str(block.tokens_processed),
                    "yes" if block.is_consolidated else "no",
                    block.sealed_at.strftime("%Y-%m-%d %H:%M"),
                    str(len(block.messages)),
                )
            console.print(table)

    run_async(_show())


@memory.command("export")
@click.argument("conversation_id")
@click.option(
    "--output",
    "-o",
    type=click.Path(dir_okay=False, path_type=Path),
    required=True,
    help="Path to write JSON export.",
)
@click.pass_context
def export_chain(ctx: click.Context, conversation_id: str, output: Path) -> None:
    """Export a memory chain to JSON."""

    async def _export() -> None:
        store = SQLiteMemoryStore(str(ctx.obj["config"].storage.db_url))
        await store.initialize()
        chain = await store.get_chain(conversation_id)
        if chain is None:
            console.print(f"[red]No memory chain found for {conversation_id}.[/red]")
            return

        await anyio.Path(output).write_text(json.dumps(chain.to_dict(), indent=2), encoding="utf-8")
        console.print(f"[green]Exported memory chain to {output}.[/green]")

    run_async(_export())


@memory.command("delete")
@click.argument("conversation_id")
@click.option("--yes", is_flag=True, help="Skip confirmation prompt.")
@click.pass_context
def delete_chain(ctx: click.Context, conversation_id: str, yes: bool) -> None:
    """Delete a memory chain."""

    async def _delete() -> None:
        store = SQLiteMemoryStore(str(ctx.obj["config"].storage.db_url))
        await store.initialize()
        exists = await store.get_chain(conversation_id)
        if exists is None:
            console.print(f"[red]No memory chain found for {conversation_id}.[/red]")
            return

        if not yes:
            confirm = shared_confirm(ctx, f"Delete memory chain {conversation_id}?")
            if not confirm:
                console.print("[yellow]Cancelled.[/yellow]")
                return

        deleted = await store.delete_chain(conversation_id)
        if deleted:
            console.print(f"[green]Deleted memory chain {conversation_id}.[/green]")
        else:
            console.print(f"[red]Failed to delete memory chain {conversation_id}.[/red]")

    run_async(_delete())
