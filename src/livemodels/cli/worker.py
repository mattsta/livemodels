"""``livemodels worker``: run and manage the background training worker."""

from typing import Any

import click
from rich.panel import Panel
from rich.table import Table

from livemodels.cli.common import (
    confirm,
    console,
    friendly_errors,
    get_config,
    print_json,
    run_async,
)
from livemodels.config import Config


@click.group()
def worker() -> None:
    """Run and manage the background training worker."""


@worker.command("run")
@click.option("--once", is_flag=True, help="Run at most one training cycle, then exit (for cron).")
@click.option("--force", is_flag=True, help="With --once: train now, ignoring the scheduler.")
@click.pass_context
@friendly_errors
def worker_run(ctx: click.Context, once: bool, force: bool) -> None:
    """
    Run the training worker as its own process (recommended for production).

    The worker trains from the queue on the configured schedule, evaluates each
    adapter, and promotes passing ones via the adapter registry. Running API
    servers load newly promoted adapters automatically. Stop with Ctrl-C.
    """
    from livemodels.inference.engine import DetachedEngine
    from livemodels.observability import EventLogger
    from livemodels.storage.training_state import TrainingStateRepository
    from livemodels.training.adapters import AdapterRegistry, resolve_startup_adapter
    from livemodels.training.runtime import build_training_stack

    config = get_config(ctx)

    async def _run() -> None:
        state = TrainingStateRepository(config.storage.db_url)
        await state.initialize()
        try:
            path, reason = await resolve_startup_adapter(
                AdapterRegistry(state), configured=config.model.lora_path
            )
        finally:
            await state.close()
        stack = await build_training_stack(config, DetachedEngine(path), auto_enqueue=False)
        EventLogger(stack.events)
        console.print(
            f"[bold]training worker[/bold] model={config.model.model_path} "
            f"trigger={config.training.trigger_type} start-adapter={path or 'base'} ({reason})"
        )
        try:
            if once:
                if force:
                    should, why = True, "manual_cli"
                else:
                    should, why = await stack.scheduler.should_train()
                if not should:
                    console.print(f"no training needed ({why})")
                    return
                print_json(await stack.worker.run_cycle(why))
            else:
                await stack.worker.start()
        finally:
            await stack.close()
            await stack.storage.close()

    try:
        run_async(_run())
    except KeyboardInterrupt:
        console.print("worker stopped")


@worker.command("status")
@click.pass_context
def worker_status(ctx: click.Context) -> None:
    """
    Show worker status and queue statistics.

    Displays current worker state, queue size, scheduler info, and
    recent training history.
    """
    from livemodels.storage.training_state import TrainingStateRepository
    from livemodels.training.queue import SQLiteTrainingQueue

    config: Config = ctx.obj["config"]

    async def get_status() -> Any:
        queue = SQLiteTrainingQueue(config.storage.db_url)
        state = TrainingStateRepository(config.storage.db_url)
        await queue.initialize()
        await state.initialize()

        try:
            stats = await queue.get_stats()
            last_training = await state.get_last_training()
            manual_trigger = await state.get_manual_trigger()
            return stats, last_training, manual_trigger
        finally:
            await queue.close()
            await state.close()

    stats, last_training, manual_trigger = run_async(get_status())

    # Display status
    console.print()
    console.print(Panel.fit("[bold blue]Training Worker Status[/bold blue]"))
    console.print()

    # Queue stats
    table = Table(title="Training Queue")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Total Examples", str(stats["total_size"]))
    table.add_row("Pending Examples", str(stats.get("pending_size", stats["total_size"])))
    table.add_row("Reserved Examples", str(stats.get("reserved_size", 0)))
    table.add_row("Discarded Examples", str(stats.get("discarded_size", 0)))
    table.add_row("High Priority", str(stats["priority"]["high"]))
    table.add_row("Normal Priority", str(stats["priority"]["normal"]))
    table.add_row("Low Priority", str(stats["priority"]["low"]))
    table.add_row("Last Training", last_training.isoformat() if last_training else "(none)")
    table.add_row("Manual Trigger Pending", "yes" if manual_trigger else "no")

    if manual_trigger:
        table.add_row("Trigger Force", "yes" if manual_trigger.get("force") else "no")
        table.add_row("Trigger Requested", str(manual_trigger.get("requested_at", "unknown")))
        source = manual_trigger.get("source")
        if source:
            table.add_row("Trigger Source", str(source))

    if stats["oldest_example"]:
        table.add_row(
            "Oldest Example",
            stats["oldest_example"].strftime("%Y-%m-%d %H:%M:%S"),
        )

    console.print(table)


@worker.command("trigger")
@click.option(
    "--force",
    is_flag=True,
    help="Force training even if conditions not met",
)
@click.pass_context
def worker_trigger(ctx: click.Context, force: bool) -> None:
    """
    Manually trigger a training cycle.

    Use this to force training without waiting for the scheduled trigger.

    Examples:

        # Trigger if conditions are met
        livemodels worker trigger

        # Force training regardless
        livemodels worker trigger --force
    """
    from livemodels.storage.training_state import TrainingStateRepository

    config: Config = ctx.obj["config"]

    async def persist_trigger() -> dict | None:
        state = TrainingStateRepository(config.storage.db_url)
        await state.initialize()
        try:
            existing = await state.get_manual_trigger()
            await state.set_manual_trigger(
                force=force,
                source="cli.worker trigger",
            )
            return existing
        finally:
            await state.close()

    existing_trigger = run_async(persist_trigger())

    console.print()
    if existing_trigger:
        console.print("[yellow]Existing pending trigger replaced.[/yellow]")
    console.print("[bold green]Training trigger persisted.[/bold green]")
    console.print(f"  Force mode: {'yes' if force else 'no'}")
    if force:
        console.print("  Behavior: next worker poll runs training immediately.")
    else:
        console.print(
            f"  Behavior: runs when queue has at least {config.training.min_examples_for_training} examples."
        )
    console.print(
        "[dim]A running worker picks this up on its next poll "
        "(`livemodels worker run`, `serve --auto-train`, or `chat --auto-train`).[/dim]"
    )


@worker.command("queue-clear")
@click.option(
    "--yes",
    is_flag=True,
    help="Skip confirmation",
)
@click.pass_context
def queue_clear(ctx: click.Context, yes: bool) -> None:
    """
    Clear the training queue.

    WARNING: This removes all pending training examples.

    Use this if you want to restart training with a clean slate.
    """
    config: Config = ctx.obj["config"]

    if not yes:
        console.print("[yellow]WARNING:[/yellow] This will delete all queued training examples.")
        if not confirm(ctx, "Are you sure?"):
            console.print("[dim]Cancelled.[/dim]")
            return

    async def clear_queue() -> Any:
        from livemodels.training.queue import SQLiteTrainingQueue

        queue = SQLiteTrainingQueue(config.storage.db_url)
        await queue.initialize()

        try:
            count = await queue.clear()
            return count
        finally:
            await queue.close()

    count = run_async(clear_queue())
    console.print(f"[green]Cleared {count} examples from queue.[/green]")


@worker.command("queue-peek")
@click.option(
    "--limit",
    "-n",
    type=int,
    default=10,
    help="Number of examples to show",
)
@click.pass_context
def queue_peek(ctx: click.Context, limit: int) -> None:
    """
    View next examples in queue without removing them.

    Shows what will be trained next.
    """
    config: Config = ctx.obj["config"]

    async def peek_queue() -> Any:
        from livemodels.training.queue import SQLiteTrainingQueue

        queue = SQLiteTrainingQueue(config.storage.db_url)
        await queue.initialize()

        try:
            examples = await queue.peek(limit)
            return examples
        finally:
            await queue.close()

    examples = run_async(peek_queue())

    if not examples:
        console.print("[yellow]Queue is empty.[/yellow]")
        return

    console.print()
    console.print(f"[bold]Next {len(examples)} Examples:[/bold]")
    console.print()

    for i, ex in enumerate(examples, 1):
        console.print(f"[cyan]{i}.[/cyan] [dim]{ex.conversation_id[:8]}...[/dim]")
        console.print(f"   Prompt: {ex.prompt[:80]}...")
        console.print(f"   Completion: {ex.completion[:80]}...")
        console.print()
