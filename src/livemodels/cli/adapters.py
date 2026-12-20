"""``livemodels adapters``: inspect, promote and roll back LoRA adapters."""

from __future__ import annotations

import json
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
from livemodels.config import Config


async def _with_registry(config: Config, fn: Any) -> Any:
    from livemodels.storage.training_state import TrainingStateRepository
    from livemodels.training.adapters import AdapterRegistry

    state = TrainingStateRepository(config.storage.db_url)
    await state.initialize()
    try:
        return await fn(AdapterRegistry(state))
    finally:
        await state.close()


def _eval_status(path: Path) -> str:
    from livemodels.evaluation import REPORT_FILENAME

    report = path / REPORT_FILENAME
    if not report.exists():
        return "-"
    try:
        return "pass" if json.loads(report.read_text()).get("passed") else "fail"
    except (OSError, json.JSONDecodeError):
        return "?"


@click.group()
def adapters() -> None:
    """Manage trained LoRA adapters and which one is served by default."""


@adapters.command("list")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
@friendly_errors
def list_adapters(ctx: click.Context, as_json: bool) -> None:
    """List adapters under the loras directory with evaluation status."""
    from livemodels.inference.lora_manager import adapter_base_model

    config = get_config(ctx)
    active = run_async(_with_registry(config, lambda r: r.get_active()))
    root = config.storage.loras_dir
    rows: list[dict[str, Any]] = []
    for cfg in sorted(root.rglob("adapter_config.json")):
        path = cfg.parent
        if "checkpoints" in path.parts:
            continue
        rows.append(
            {
                "path": str(path),
                "name": str(path.relative_to(root)),
                "base_model": adapter_base_model(path),
                "eval": _eval_status(path),
                "active": bool(active and Path(active.path) == path.resolve()),
                "modified": path.stat().st_mtime,
            }
        )
    rows.sort(key=lambda r: float(r["modified"]), reverse=True)
    if as_json:
        print_json(rows)
        return
    table = Table(title=f"Adapters in {root}")
    for col in ("", "name", "eval", "base model"):
        table.add_column(col)
    for r in rows:
        table.add_row(
            "[green]●[/green]" if r["active"] else "",
            str(r["name"]),
            str(r["eval"]),
            str(r["base_model"] or "?"),
        )
    console.print(table if rows else f"No adapters under {root}")


@adapters.command("current")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
@friendly_errors
def current(ctx: click.Context, as_json: bool) -> None:
    """Show the promoted adapter and promotion history."""
    config = get_config(ctx)

    async def _get(registry: Any) -> tuple[Any, Any]:
        return await registry.get_active(), await registry.history()

    active, history = run_async(_with_registry(config, _get))
    if as_json:
        print_json(
            {
                "active": active.__dict__ if active else None,
                "history": [h.__dict__ for h in history],
            }
        )
        return
    if active:
        console.print(
            f"Active: [cyan]{active.version_id}[/cyan] ({active.source}, {active.promoted_at})"
        )
        console.print(f"  {active.path}")
    else:
        console.print("Active: (base model)")
    for h in history[:10]:
        console.print(f"  previous: {h.version_id}  {h.promoted_at}  {h.path}")


@adapters.command("promote")
@click.argument("path", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--force", is_flag=True, help="Promote even if its evaluation report failed.")
@click.pass_context
@friendly_errors
def promote(ctx: click.Context, path: Path, force: bool) -> None:
    """
    Make PATH the default adapter for chat/serve/worker.

    Running servers pick it up on restart, or immediately via
    POST /v1/admin/adapters/promote.
    """
    from livemodels.inference.lora_manager import adapter_base_model, validate_adapter_dir

    config = get_config(ctx)
    validate_adapter_dir(path)
    base = adapter_base_model(path)
    if base and base != config.model.model_path:
        console.print(
            f"[yellow]Warning:[/yellow] adapter was trained on {base}; config uses {config.model.model_path}"
        )
    status = _eval_status(path)
    if status == "fail" and not force:
        raise click.UsageError("adapter failed evaluation (see livemodels_eval.json); use --force")
    if status == "-" and not confirm(ctx, "Adapter has no evaluation report. Promote anyway?"):
        return
    record = run_async(
        _with_registry(
            config, lambda r: r.promote(path, source="manual", evaluation={"status": status})
        )
    )
    console.print(f"[green]✓[/green] promoted {record.version_id}")


@adapters.command("rollback")
@click.pass_context
@friendly_errors
def rollback(ctx: click.Context) -> None:
    """Restore the previously promoted adapter."""
    config = get_config(ctx)
    record = run_async(_with_registry(config, lambda r: r.rollback()))
    console.print(
        f"[green]✓[/green] active adapter: {record.version_id if record else '(base model)'}"
    )


@adapters.command("clear")
@click.pass_context
@friendly_errors
def clear(ctx: click.Context) -> None:
    """Serve the base model by default (keeps history for rollback)."""
    config = get_config(ctx)
    run_async(_with_registry(config, lambda r: r.clear()))
    console.print("[green]✓[/green] serving the base model by default")
