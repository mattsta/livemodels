"""
``livemodels`` command-line interface.

Global options apply to every subcommand::

    livemodels [-c config.yaml] [-v] [-y] [--log-format json] <command> ...
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import click

from livemodels import __version__
from livemodels.cli.common import console, friendly_errors, get_config, print_json, run_async
from livemodels.config import load_config
from livemodels.observability import configure_logging


@click.group(context_settings={"help_option_names": ["-h", "--help"], "max_content_width": 100})
@click.version_option(version=__version__, prog_name="livemodels")
@click.option(
    "--config",
    "-c",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    envvar="LIVEMODELS_CONFIG",
    help="YAML config file (default: $LIVEMODELS_CONFIG or ./livemodels.yaml if present).",
)
@click.option("--verbose", "-v", is_flag=True, help="Debug logging and full tracebacks.")
@click.option("--yes", "-y", is_flag=True, help="Assume yes for confirmation prompts.")
@click.option(
    "--log-format",
    type=click.Choice(["console", "json"]),
    default=None,
    help="Override logging.format.",
)
@click.option(
    "--log-level",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"], case_sensitive=False),
    default=None,
    help="Override logging.level.",
)
@click.pass_context
def cli(
    ctx: click.Context,
    config_path: Path | None,
    verbose: bool,
    yes: bool,
    log_format: str | None,
    log_level: str | None,
) -> None:
    """
    LiveModels: continuous learning for local LLMs.

    Chat with a model, give feedback (!good / !bad / !correct), train LoRA
    adapters from your conversations, evaluate them, and promote the ones that
    actually improve.

    \b
    Quick start:
      livemodels doctor                 # check your environment
      livemodels init                   # create the database
      livemodels chat                   # talk; feedback is recorded
      livemodels train sft -o ./my-lora # train from conversations
      livemodels eval --adapter ./my-lora
      livemodels chat --lora ./my-lora
    """
    ctx.ensure_object(dict)
    try:
        config = load_config(config_path)
    except Exception as exc:
        console.print(f"[red]Invalid configuration:[/red] {exc}")
        sys.exit(2)

    level = "DEBUG" if verbose else (log_level or config.logging.level)
    configure_logging(level, log_format or config.logging.format)
    for feature in config.experimental_features():
        logging.getLogger("livemodels").warning(
            "experimental feature enabled: %s (see docs/EXPERIMENTAL.md)", feature
        )
    ctx.obj.update(config=config, verbose=verbose, yes=yes, config_path=config_path)


@cli.command()
@click.pass_context
@friendly_errors
def init(ctx: click.Context) -> None:
    """Create the data directory and database (idempotent)."""
    from livemodels.storage.conversations import ConversationRepository
    from livemodels.storage.database import SCHEMA_VERSION
    from livemodels.storage.training_state import SCHEMA_VERSION_KEY, TrainingStateRepository

    config = get_config(ctx)

    async def _init() -> None:
        repo = ConversationRepository(config.storage.db_url)
        state = TrainingStateRepository(config.storage.db_url)
        try:
            await repo.initialize()  # creates every table (shared metadata)
            await state.initialize()
            await state.set_state(SCHEMA_VERSION_KEY, {"version": SCHEMA_VERSION})
        finally:
            await repo.close()
            await state.close()

    run_async(_init())
    console.print("[green]✓[/green] LiveModels initialized")
    console.print(f"  data dir : {config.storage.data_dir}")
    console.print(f"  database : {config.storage.db_url}")
    console.print(f"  adapters : {config.storage.loras_dir}")
    console.print(f"  model    : {config.model.model_path}")
    console.print(
        "\nNext: [bold]livemodels chat[/bold]  (or `livemodels doctor` to check your setup)"
    )


@cli.command()
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output.")
@click.pass_context
@friendly_errors
def status(ctx: click.Context, as_json: bool) -> None:
    """Show data, queue, adapter and recent training-run status."""
    from rich.table import Table

    config = get_config(ctx)
    data = run_async(collect_status(config))
    if as_json:
        print_json(data)
        return

    console.print(f"[bold]LiveModels {__version__}[/bold]  model={config.model.model_path}")
    console.print(f"  database: {config.storage.db_url}")
    console.print(f"  conversations: {data['conversations_total']}")
    q = data["queue"]
    console.print(
        f"  training queue: {q['pending_size']} pending, {q['reserved_size']} reserved, "
        f"{q['discarded_size']} discarded"
    )
    active = data["active_adapter"]
    if active:
        console.print(f"  active adapter: [cyan]{active['version_id']}[/cyan] ({active['path']})")
    else:
        console.print("  active adapter: (base model)")
    console.print(f"  last training: {data['last_training'] or '(never)'}")
    if data["manual_trigger"]:
        console.print("  manual trigger: pending")

    runs = data["recent_runs"]
    if runs:
        table = Table(title="Recent training runs")
        for col in ("run", "type", "status", "examples", "eval", "created", "output"):
            table.add_column(col)
        for run in runs:
            table.add_row(
                run["run_id"][:8],
                run["run_type"],
                run["status"],
                str(run["examples"] if run["examples"] is not None else "-"),
                run["eval"],
                run["created_at"][:16],
                run["output_path"] or "-",
            )
        console.print(table)


async def collect_status(config: Any) -> dict[str, Any]:
    """Gather status data (shared by `status` and the API)."""
    from livemodels.storage.conversations import ConversationRepository
    from livemodels.storage.training_runs import TrainingRunRepository
    from livemodels.storage.training_state import TrainingStateRepository
    from livemodels.training.adapters import AdapterRegistry
    from livemodels.training.queue import SQLiteTrainingQueue

    db = config.storage.db_url
    repo, queue, runs, state = (
        ConversationRepository(db),
        SQLiteTrainingQueue(db),
        TrainingRunRepository(db),
        TrainingStateRepository(db),
    )
    try:
        for r in (repo, queue, runs, state):
            await r.initialize()
        active = await AdapterRegistry(state).get_active()
        last = await state.get_last_training()
        recent = await runs.list_runs(limit=5)
        return {
            "conversations_total": await repo.count(),
            "queue": await queue.get_stats(),
            "active_adapter": active.__dict__ if active else None,
            "last_training": last.isoformat() if last else None,
            "manual_trigger": await state.get_manual_trigger(),
            "recent_runs": [
                {
                    "run_id": r.run_id,
                    "run_type": r.run_type,
                    "status": r.status,
                    "examples": r.examples_used if r.examples_used is not None else r.pairs_total,
                    "eval": _eval_label(r.validation_metrics),
                    "created_at": r.created_at.isoformat(),
                    "output_path": r.output_path,
                }
                for r in recent
            ],
        }
    finally:
        for r in (repo, queue, runs, state):
            await r.close()


def _eval_label(validation: dict[str, Any] | None) -> str:
    if not validation or "passed" not in validation:
        return "-"
    return "pass" if validation["passed"] else "fail"


def _register_subcommands() -> None:
    from livemodels.cli import (
        adapters,
        chat,
        config_cmd,
        consolidate,
        conversations,
        doctor,
        evaluate,
        experiments,
        extensions,
        memory,
        persona,
        prefs,
        serve,
        train,
        worker,
    )

    for command in (
        chat.chat,
        train.train,
        evaluate.eval_cmd,
        adapters.adapters,
        worker.worker,
        serve.serve,
        prefs.prefs,
        conversations.conversations,
        consolidate.consolidate,
        doctor.doctor,
        config_cmd.config_group,
        persona.persona,
        experiments.experiments,
        extensions.extensions,
        memory.memory,
    ):
        cli.add_command(command)


_register_subcommands()


if __name__ == "__main__":
    cli()
