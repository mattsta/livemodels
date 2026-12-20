"""``livemodels conversations``: list, inspect, export and erase stored conversations."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import click
from rich.table import Table

from livemodels.cli.common import (
    confirm,
    console,
    friendly_errors,
    get_config,
    print_json,
    run_async,
)
from livemodels.core.conversation import Conversation


def _conversation_dict(conv: Conversation) -> dict[str, Any]:
    return {
        "id": conv.id,
        "created_at": conv.created_at.isoformat(),
        "outcome": conv.outcome,
        "metadata": conv.metadata,
        "messages": [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "feedback": m.feedback,
                "correction": m.correction,
                "timestamp": m.timestamp.isoformat(),
            }
            for m in conv.messages
        ],
    }


@click.group()
def conversations() -> None:
    """Inspect, export and delete stored conversations."""


@conversations.command("list")
@click.option("--limit", "-n", type=int, default=20, show_default=True)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
@friendly_errors
def list_conversations(ctx: click.Context, limit: int, as_json: bool) -> None:
    """Most recent conversations."""
    from livemodels.storage.conversations import ConversationRepository

    config = get_config(ctx)

    async def _list() -> list[Conversation]:
        repo = ConversationRepository(config.storage.db_url)
        await repo.initialize()
        try:
            return await repo.list_recent(limit=limit)
        finally:
            await repo.close()

    convs = run_async(_list())
    if as_json:
        print_json([_conversation_dict(c) for c in convs])
        return
    table = Table(title="Conversations")
    for col in ("id", "created", "turns", "feedback", "first user message"):
        table.add_column(col)
    for c in convs:
        rated = sum(1 for m in c.messages if m.feedback or m.correction)
        first = next((m.content for m in c.messages if m.role == "user"), "")
        table.add_row(
            c.id,
            c.created_at.strftime("%Y-%m-%d %H:%M"),
            str(len(c.messages)),
            str(rated),
            first[:60],
        )
    console.print(table if convs else "No conversations yet.")


@conversations.command("show")
@click.argument("conversation_id")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
@friendly_errors
def show_conversation(ctx: click.Context, conversation_id: str, as_json: bool) -> None:
    """Print one conversation with feedback and corrections."""
    from livemodels.storage.conversations import ConversationRepository

    config = get_config(ctx)

    async def _get() -> Conversation | None:
        repo = ConversationRepository(config.storage.db_url)
        await repo.initialize()
        try:
            return await repo.get(conversation_id)
        finally:
            await repo.close()

    conv = run_async(_get())
    if conv is None:
        raise click.ClickException(f"Conversation {conversation_id} not found")
    if as_json:
        print_json(_conversation_dict(conv))
        return
    for m in conv.messages:
        tag = f" [{m.feedback}]" if m.feedback else ""
        console.print(f"[bold]{m.role}[/bold]{tag}: {m.content}", highlight=False)
        if m.correction:
            console.print(f"  [yellow]correction:[/yellow] {m.correction}", highlight=False)


@conversations.command("export")
@click.option("--output", "-o", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--since", type=click.DateTime(formats=["%Y-%m-%d"]))
@click.option("--limit", type=int, default=None)
@click.pass_context
@friendly_errors
def export_conversations(
    ctx: click.Context, output: Path, since: datetime | None, limit: int | None
) -> None:
    """Export conversations to JSONL (one conversation per line)."""
    from livemodels.storage.conversations import ConversationRepository

    config = get_config(ctx)

    async def _export() -> int:
        repo = ConversationRepository(config.storage.db_url)
        await repo.initialize()
        try:
            convs = await repo.list_for_training(since=since, limit=limit)
        finally:
            await repo.close()
        with output.open("w") as fh:
            for c in convs:
                fh.write(json.dumps(_conversation_dict(c)) + "\n")
        return len(convs)

    count = run_async(_export())
    console.print(f"[green]✓[/green] exported {count} conversations to {output}")


@conversations.command("delete")
@click.argument("conversation_ids", nargs=-1, required=True)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
@friendly_errors
def delete_conversations(
    ctx: click.Context, conversation_ids: tuple[str, ...], as_json: bool
) -> None:
    """
    Permanently erase conversations and all derived training data.

    Removes messages, queued training examples, preference pairs and memory
    chains. Adapters already trained on this data are not modified (see
    docs/RUNBOOK.md, "Data erasure").
    """
    from livemodels.storage.privacy import purge_conversations

    config = get_config(ctx)
    if not confirm(
        ctx, f"Permanently delete {len(conversation_ids)} conversation(s) and derived data?"
    ):
        return
    report = run_async(
        purge_conversations(
            config.storage.db_url, conversation_ids, adapters_dir=config.storage.loras_dir
        )
    )
    if as_json:
        print_json(report.to_dict())
        return
    console.print(
        f"[green]✓[/green] deleted {report.conversations} conversation(s), {report.messages} messages, "
        f"{report.queue_items} queued examples, {report.preference_rows} preference rows, "
        f"{report.memory_chains} memory chains, {report.holdout_lines} holdout lines"
    )
    if report.missing:
        console.print(f"[yellow]not found:[/yellow] {', '.join(report.missing)}")
