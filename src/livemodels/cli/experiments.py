"""
Experiment inspection and reporting commands.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.table import Table

from livemodels.cli.common import run_async
from livemodels.experiments.replay import (
    ReplayCandidatePolicy,
    ReplayEvaluationConfig,
    evaluate_policy_replay_from_conversations,
)
from livemodels.experiments.replay_artifacts import (
    ReplayArtifact,
    diff_policy_replay_artifacts,
    list_policy_replay_artifacts,
    read_policy_replay_artifact,
    resolve_policy_replay_artifact_reference,
    summarize_policy_replay_artifact,
    write_policy_replay_artifact,
)
from livemodels.experiments.report import build_experiment_report, build_experiment_report_entry
from livemodels.storage.conversations import ConversationRepository
from livemodels.storage.training_state import TrainingStateRepository

console = Console()


@click.group()
def experiments() -> None:
    """Inspect experiment state and performance reports."""


def _format_metric(value: Any) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def _parse_since(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        pass
    try:
        return datetime.strptime(text, "%Y-%m-%d")
    except ValueError as exc:
        raise click.BadParameter("Invalid --since format. Use YYYY-MM-DD or ISO datetime.") from exc


def _render_replay_diff(diff_payload: dict[str, Any]) -> None:
    base = diff_payload.get("base")
    base_data = base if isinstance(base, dict) else {}
    target = diff_payload.get("target")
    target_data = target if isinstance(target, dict) else {}
    summary = diff_payload.get("summary")
    summary_data = summary if isinstance(summary, dict) else {}

    console.print("[bold]Replay Diff[/bold]")
    console.print(f"Base: {base_data.get('path') or base_data.get('generated_at') or '-'}")
    console.print(f"Target: {target_data.get('path') or target_data.get('generated_at') or '-'}")
    console.print(f"Record delta: {summary_data.get('record_count_delta', 0)}")
    console.print(
        "Mean reward: "
        f"{_format_metric(summary_data.get('mean_reward_base'))} -> "
        f"{_format_metric(summary_data.get('mean_reward_target'))} "
        f"(delta={_format_metric(summary_data.get('mean_reward_delta'))})"
    )
    console.print(
        "Mean confidence: "
        f"{_format_metric(summary_data.get('mean_confidence_base'))} -> "
        f"{_format_metric(summary_data.get('mean_confidence_target'))} "
        f"(delta={_format_metric(summary_data.get('mean_confidence_delta'))})"
    )
    console.print(
        f"Trend: {summary_data.get('trend_direction_base', '-')}"
        f" -> {summary_data.get('trend_direction_target', '-')}, "
        f"slope delta={_format_metric(summary_data.get('trend_slope_delta'))}"
    )

    actions = diff_payload.get("actions")
    rows = actions if isinstance(actions, list) else []
    if not rows:
        return

    console.print()
    table = Table(title="Per-Action Replay Deltas")
    table.add_column("Action", style="cyan")
    table.add_column("Base Count", style="magenta", justify="right")
    table.add_column("Target Count", style="magenta", justify="right")
    table.add_column("Count Delta", style="magenta", justify="right")
    table.add_column("Reward Delta", style="green", justify="right")
    table.add_column("Confidence Delta", style="yellow", justify="right")
    for row in rows:
        if not isinstance(row, dict):
            continue
        table.add_row(
            str(row.get("action", "")),
            str(row.get("base_count", 0)),
            str(row.get("target_count", 0)),
            str(row.get("count_delta", 0)),
            _format_metric(row.get("mean_reward_delta")),
            _format_metric(row.get("mean_confidence_delta")),
        )
    console.print(table)


@experiments.command("report")
@click.option(
    "--namespace",
    type=click.Choice(["personality", "lora"], case_sensitive=False),
    required=True,
    help="Experiment namespace to inspect.",
)
@click.option("--experiment-id", default=None, help="Optional single experiment ID.")
@click.option(
    "--limit", type=int, default=50, show_default=True, help="Max experiments to include."
)
@click.option("--json", "as_json", is_flag=True, help="Print JSON report payload.")
@click.option("--include-state", is_flag=True, help="Include raw state blobs in report output.")
@click.pass_context
def experiments_report(
    ctx: click.Context,
    namespace: str,
    experiment_id: str | None,
    limit: int,
    as_json: bool,
    include_state: bool,
) -> None:
    """Show unified experiment report(s)."""
    config = ctx.obj["config"]
    namespace_norm = namespace.strip().lower()

    async def _load_report() -> dict[str, Any] | None:
        repo = TrainingStateRepository(config.storage.db_url)
        await repo.initialize()
        try:
            if experiment_id:
                key = f"{namespace_norm}_experiment:{experiment_id}"
                record = await repo.get_state_with_updated_at(key)
                if record is None:
                    return None
                state, updated_at = record
                return build_experiment_report_entry(
                    namespace=namespace_norm,
                    experiment_id=experiment_id,
                    state=state,
                    updated_at=updated_at,
                    include_state=include_state,
                )

            prefix = f"{namespace_norm}_experiment:"
            states = await repo.list_states(prefix=prefix, limit=limit)
            return build_experiment_report(
                namespace=namespace_norm,
                states=states,
                include_state=include_state,
            )
        finally:
            await repo.close()

    payload = run_async(_load_report())
    if payload is None:
        console.print(f"[red]Experiment not found:[/red] {experiment_id}")
        raise SystemExit(1)

    if as_json:
        console.print_json(json.dumps(payload, indent=2))
        return

    if experiment_id:
        metrics = payload.get("variant_metrics")
        rows = metrics if isinstance(metrics, list) else []
        console.print(
            f"[bold]Experiment Report[/bold] {payload.get('namespace')} / {experiment_id}"
        )
        console.print(f"Algorithm: {payload.get('algorithm')}")
        console.print(f"Observations: {payload.get('total_observations')}")
        console.print(f"Best variant: {payload.get('best_variant') or '-'}")
        console.print(f"Updated at: {payload.get('updated_at') or '-'}")
        console.print()

        table = Table(title="Variant Metrics")
        table.add_column("Variant", style="cyan")
        table.add_column("Observations", style="magenta", justify="right")
        table.add_column("Mean Reward", style="green", justify="right")
        has_posterior = any(isinstance(row, dict) and "posterior_mean" in row for row in rows)
        if has_posterior:
            table.add_column("Posterior Mean", style="yellow", justify="right")

        for row in rows:
            if not isinstance(row, dict):
                continue
            cells = [
                str(row.get("variant", "")),
                str(row.get("observations", 0)),
                _format_metric(row.get("mean_reward")),
            ]
            if has_posterior:
                cells.append(_format_metric(row.get("posterior_mean")))
            table.add_row(*cells)
        console.print(table)
        return

    summary = payload.get("summary")
    summary_data = summary if isinstance(summary, dict) else {}
    console.print(f"[bold]Namespace Report[/bold] {payload.get('namespace')}")
    console.print(f"Generated at: {payload.get('generated_at')}")
    console.print(f"Experiments: {summary_data.get('experiments', 0)}")
    console.print(f"Total observations: {summary_data.get('total_observations', 0)}")
    console.print()

    entries = payload.get("experiments")
    report_entries = entries if isinstance(entries, list) else []

    table = Table(title="Experiments")
    table.add_column("Experiment", style="cyan")
    table.add_column("Algorithm", style="white")
    table.add_column("Variants", style="magenta", justify="right")
    table.add_column("Observations", style="green", justify="right")
    table.add_column("Best", style="yellow")
    table.add_column("Updated", style="white")

    for entry in report_entries:
        if not isinstance(entry, dict):
            continue
        metrics = entry.get("variant_metrics")
        rows = metrics if isinstance(metrics, list) else []
        table.add_row(
            str(entry.get("experiment_id", "")),
            str(entry.get("algorithm", "")),
            str(len(rows)),
            str(entry.get("total_observations", 0)),
            str(entry.get("best_variant") or "-"),
            str(entry.get("updated_at") or "-"),
        )

    console.print(table)


@experiments.command("replay-policy")
@click.option(
    "--since",
    default=None,
    help="Only include conversations created since this timestamp (YYYY-MM-DD or ISO datetime).",
)
@click.option(
    "--limit", type=int, default=2000, show_default=True, help="Max conversations to scan."
)
@click.option(
    "--min-confidence",
    type=float,
    default=None,
    help="Minimum policy confidence for baseline replay inclusion.",
)
@click.option(
    "--candidate-min-confidence",
    type=float,
    default=None,
    help="Optional candidate profile confidence threshold.",
)
@click.option(
    "--candidate-allow-action",
    "candidate_allowed_actions",
    multiple=True,
    help="Action allowed by candidate profile (repeatable).",
)
@click.option(
    "--candidate-block-action",
    "candidate_blocked_actions",
    multiple=True,
    help="Action blocked by candidate profile (repeatable).",
)
@click.option(
    "--candidate-name",
    default="candidate",
    show_default=True,
    help="Candidate profile display name.",
)
@click.option(
    "--artifact-dir",
    type=click.Path(path_type=Path, file_okay=False, dir_okay=True),
    default=None,
    help="Optional directory where replay artifacts will be persisted.",
)
@click.option(
    "--label",
    default=None,
    help="Optional artifact label (used only with --artifact-dir).",
)
@click.option(
    "--compare-to",
    default=None,
    help="Optional artifact reference to diff against (path, filename, latest, previous).",
)
@click.option("--json", "as_json", is_flag=True, help="Print replay scorecard as JSON.")
@click.pass_context
def replay_policy(
    ctx: click.Context,
    since: str | None,
    limit: int,
    min_confidence: float | None,
    candidate_min_confidence: float | None,
    candidate_allowed_actions: tuple[str, ...],
    candidate_blocked_actions: tuple[str, ...],
    candidate_name: str,
    artifact_dir: Path | None,
    label: str | None,
    compare_to: str | None,
    as_json: bool,
) -> None:
    """Run offline policy replay evaluation over stored conversations."""
    config = ctx.obj["config"]
    since_dt = _parse_since(since)

    async def _evaluate() -> dict[str, Any]:
        repo = ConversationRepository(config.storage.db_url)
        await repo.initialize()
        try:
            conversations = await repo.list_for_training(since=since_dt, limit=limit)
        finally:
            await repo.close()

        candidate = None
        if (
            candidate_min_confidence is not None
            or candidate_allowed_actions
            or candidate_blocked_actions
        ):
            candidate = ReplayCandidatePolicy(
                name=candidate_name,
                min_confidence=candidate_min_confidence,
                allowed_actions=tuple(candidate_allowed_actions),
                blocked_actions=tuple(candidate_blocked_actions),
            )

        replay_config = ReplayEvaluationConfig(min_confidence=min_confidence)
        return evaluate_policy_replay_from_conversations(
            conversations,
            config=replay_config,
            candidate=candidate,
        )

    payload = run_async(_evaluate())
    if label and artifact_dir is None:
        raise click.BadParameter("--label requires --artifact-dir.", param_hint="label")

    written_artifact: ReplayArtifact | None = None
    if artifact_dir is not None:
        written_artifact = write_policy_replay_artifact(
            report=payload,
            artifact_dir=artifact_dir,
            label=label,
        )

    comparison_payload: dict[str, Any] | None = None
    if compare_to:
        try:
            base_path = resolve_policy_replay_artifact_reference(
                compare_to,
                artifact_dir=artifact_dir,
                exclude_path=written_artifact.path if written_artifact else None,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise click.BadParameter(str(exc), param_hint="compare-to") from exc

        base_artifact = read_policy_replay_artifact(base_path)
        target_artifact = written_artifact or ReplayArtifact(
            payload=payload,
            path=None,
            label=label,
            created_at=str(payload.get("generated_at")),
        )
        comparison_payload = diff_policy_replay_artifacts(
            base=base_artifact,
            target=target_artifact,
        )

    if as_json:
        output: dict[str, Any] = dict(payload)
        if written_artifact is not None:
            output["artifact"] = summarize_policy_replay_artifact(written_artifact)
        if comparison_payload is not None:
            output["comparison"] = comparison_payload
        console.print_json(json.dumps(output, indent=2))
        return

    baseline = payload.get("baseline")
    baseline_data = baseline if isinstance(baseline, dict) else {}
    trend = baseline_data.get("trend")
    trend_data = trend if isinstance(trend, dict) else {}

    console.print("[bold]Policy Replay Evaluation[/bold]")
    console.print(f"Generated at: {payload.get('generated_at')}")
    console.print(f"Conversations scanned: {payload.get('conversation_count', 0)}")
    console.print(f"Replay records: {payload.get('record_count', 0)}")
    console.print(f"Mean reward: {_format_metric(baseline_data.get('mean_reward'))}")
    console.print(f"Mean confidence: {_format_metric(baseline_data.get('mean_confidence'))}")
    console.print(
        f"Trend: {trend_data.get('direction', 'stable')} "
        f"(slope={_format_metric(trend_data.get('slope'))})"
    )
    if written_artifact is not None:
        console.print(f"Artifact: {written_artifact.path}")
    console.print()

    actions = baseline_data.get("actions")
    action_rows = actions if isinstance(actions, list) else []
    action_table = Table(title="Baseline Action Scorecard")
    action_table.add_column("Action", style="cyan")
    action_table.add_column("Count", style="magenta", justify="right")
    action_table.add_column("Mean Reward", style="green", justify="right")
    action_table.add_column("Mean Confidence", style="yellow", justify="right")
    for row in action_rows:
        if not isinstance(row, dict):
            continue
        action_table.add_row(
            str(row.get("action", "")),
            str(row.get("count", 0)),
            _format_metric(row.get("mean_reward")),
            _format_metric(row.get("mean_confidence")),
        )
    console.print(action_table)

    candidate_payload = payload.get("candidate")
    if isinstance(candidate_payload, dict):
        console.print()
        console.print(
            f"[bold]Candidate Profile[/bold] {candidate_payload.get('name', 'candidate')}"
        )
        console.print(f"Selected: {candidate_payload.get('selected_records', 0)}")
        console.print(f"Rejected: {candidate_payload.get('rejected_records', 0)}")
        console.print(f"Selection rate: {_format_metric(candidate_payload.get('selection_rate'))}")
        console.print(
            f"Mean reward (selected): {_format_metric(candidate_payload.get('mean_reward_selected'))}"
        )
        console.print(
            f"Delta vs baseline: {_format_metric(candidate_payload.get('delta_vs_baseline'))}"
        )

    if comparison_payload is not None:
        console.print()
        _render_replay_diff(comparison_payload)


@experiments.command("replay-history")
@click.option(
    "--artifact-dir",
    required=True,
    type=click.Path(path_type=Path, file_okay=False, dir_okay=True),
    help="Directory containing replay artifacts.",
)
@click.option("--limit", type=int, default=20, show_default=True, help="Max artifacts to list.")
@click.option("--json", "as_json", is_flag=True, help="Print history rows as JSON.")
def replay_history(artifact_dir: Path, limit: int, as_json: bool) -> None:
    """List persisted replay artifacts for trend history."""
    paths = list_policy_replay_artifacts(artifact_dir)
    if limit > 0:
        paths = paths[-limit:]
    artifacts = [read_policy_replay_artifact(path) for path in paths]
    rows = [summarize_policy_replay_artifact(item) for item in reversed(artifacts)]

    if as_json:
        console.print_json(json.dumps(rows, indent=2))
        return

    if not rows:
        console.print("No replay artifacts found.")
        return

    table = Table(title="Replay Artifact History")
    table.add_column("File", style="cyan")
    table.add_column("Label", style="white")
    table.add_column("Created", style="white")
    table.add_column("Records", style="magenta", justify="right")
    table.add_column("Mean Reward", style="green", justify="right")
    table.add_column("Trend", style="yellow")
    for row in rows:
        if not isinstance(row, dict):
            continue
        table.add_row(
            str(row.get("filename") or "-"),
            str(row.get("label") or "-"),
            str(row.get("created_at") or "-"),
            str(row.get("record_count", 0)),
            _format_metric(row.get("mean_reward")),
            str(row.get("trend_direction") or "-"),
        )
    console.print(table)


@experiments.command("replay-diff")
@click.option(
    "--base",
    required=True,
    help="Base artifact reference (path, filename, latest, previous).",
)
@click.option(
    "--target",
    required=True,
    help="Target artifact reference (path, filename, latest, previous).",
)
@click.option(
    "--artifact-dir",
    default=None,
    type=click.Path(path_type=Path, file_okay=False, dir_okay=True),
    help="Optional artifact directory used to resolve filename/alias references.",
)
@click.option("--json", "as_json", is_flag=True, help="Print replay diff payload as JSON.")
def replay_diff(
    base: str,
    target: str,
    artifact_dir: Path | None,
    as_json: bool,
) -> None:
    """Diff two replay artifacts and report reward/confidence/action deltas."""
    try:
        base_path = resolve_policy_replay_artifact_reference(base, artifact_dir=artifact_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise click.BadParameter(str(exc), param_hint="base") from exc

    try:
        target_path = resolve_policy_replay_artifact_reference(target, artifact_dir=artifact_dir)
    except (FileNotFoundError, ValueError) as exc:
        raise click.BadParameter(str(exc), param_hint="target") from exc

    diff_payload = diff_policy_replay_artifacts(
        base=read_policy_replay_artifact(base_path),
        target=read_policy_replay_artifact(target_path),
    )

    if as_json:
        console.print_json(json.dumps(diff_payload, indent=2))
        return

    _render_replay_diff(diff_payload)
