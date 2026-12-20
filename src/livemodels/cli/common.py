"""Shared CLI helpers: context access, confirmations, JSON output, reports."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import sys
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, TypeVar

import click
from rich.console import Console
from rich.table import Table

from livemodels.config import Config

console = Console()
err_console = Console(stderr=True)
log = logging.getLogger("livemodels.cli")

T = TypeVar("T")


def get_config(ctx: click.Context) -> Config:
    """The loaded :class:`Config` (state directories are created on first access)."""
    root = ctx.find_root()
    obj = root.ensure_object(dict)
    config: Config = obj["config"]
    if not obj.get("dirs_ready"):
        config.ensure_directories()
        obj["dirs_ready"] = True
    return config


def assume_yes(ctx: click.Context) -> bool:
    return bool(ctx.find_root().ensure_object(dict).get("yes"))


def confirm(ctx: click.Context, message: str, *, default: bool = False) -> bool:
    """Ask for confirmation unless ``--yes`` was given; refuse when stdin isn't a TTY."""
    if assume_yes(ctx):
        return True
    if not sys.stdin.isatty():
        raise click.UsageError(f"{message} (non-interactive: pass --yes to proceed)")
    return click.confirm(message, default=default)


def run_async(coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine, then dispose any database engines it left open."""

    async def _run() -> T:
        from livemodels.storage.database import dispose_all_engines

        try:
            return await coro
        finally:
            await dispose_all_engines()

    return asyncio.run(_run())


def print_json(data: Any) -> None:
    click.echo(json.dumps(data, indent=2, default=str))


def friendly_errors(fn: Callable[..., T]) -> Callable[..., T]:
    """Turn expected failures into one-line errors (tracebacks with ``-v``)."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> T:
        try:
            return fn(*args, **kwargs)
        except (click.ClickException, click.Abort, KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:
            ctx = click.get_current_context(silent=True)
            verbose = bool(ctx and ctx.find_root().ensure_object(dict).get("verbose"))
            if verbose:
                raise
            err_console.print(f"[red]Error:[/red] {exc}")
            err_console.print(
                "[dim]Re-run with -v for a traceback; `livemodels doctor` checks your setup.[/dim]"
            )
            sys.exit(1)

    return wrapper


async def with_resources(fn: Callable[[], Awaitable[T]], *closers: Any) -> T:
    try:
        return await fn()
    finally:
        for closer in closers:
            await closer.close()


def render_evaluation(report: dict[str, Any], *, title: str = "Evaluation") -> None:
    """Pretty-print an EvaluationReport dict."""
    status = "[green]PASS[/green]" if report.get("passed") else "[red]FAIL[/red]"
    console.print(
        f"\n[bold]{title}[/bold]: {status}  (candidate={report.get('candidate')}, baseline={report.get('baseline')})"
    )

    table = Table(show_header=True, header_style="bold")
    table.add_column("Check")
    table.add_column("Result")
    table.add_column("Detail")
    colors = {"pass": "green", "fail": "red", "skip": "yellow"}
    for check in report.get("checks", []):
        color = colors.get(check["status"], "white")
        table.add_row(check["name"], f"[{color}]{check['status']}[/{color}]", check["detail"])
    console.print(table)

    metrics = Table(
        show_header=True, header_style="bold", title="Loss (nats/token, lower is better)"
    )
    metrics.add_column("Set")
    metrics.add_column("Examples", justify="right")
    metrics.add_column("Baseline", justify="right")
    metrics.add_column("Candidate", justify="right")
    metrics.add_column("Δ rel", justify="right")
    metrics.add_column("Win rate", justify="right")
    metrics.add_column("95% CI Δ", justify="right")
    for label, key in (
        ("held-out", "holdout"),
        ("held-out vs base", "holdout_vs_base"),
        ("anchors vs base", "anchors"),
    ):
        cmp = report.get(key)
        if not cmp:
            continue
        ci = cmp.get("ci95")
        metrics.add_row(
            f"{label} ({cmp['baseline_name']})",
            str(cmp["candidate"]["examples"]),
            f"{cmp['baseline']['mean_nll']:.4f}",
            f"{cmp['candidate']['mean_nll']:.4f}",
            f"{cmp['relative_change']:+.1%}",
            f"{cmp['win_rate']:.0%}" if cmp["win_rate"] == cmp["win_rate"] else "-",
            f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "-",
        )
    if metrics.row_count:
        console.print(metrics)
