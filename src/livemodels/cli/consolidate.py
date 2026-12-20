"""``livemodels consolidate``: merge an adapter into a new base model."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import click
from rich.panel import Panel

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
def consolidate() -> None:
    """Merge adapters into base models ("sleep" consolidation)."""


@consolidate.command("merge")
@click.option("--base", "-b", help="Base model ID or path (default: the adapter's base model).")
@click.option(
    "--lora",
    "-l",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Adapter to merge.",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    help="Output dir (default: <models_dir>/merged-<time>).",
)
@click.option(
    "--replay/--no-replay",
    default=None,
    help="Run the replay fine-tune (default: consolidation.replay_ratio > 0).",
)
@click.option(
    "--skip-validation",
    is_flag=True,
    help="Skip merge-fidelity and anchor checks (not recommended).",
)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
@friendly_errors
def consolidate_merge(
    ctx: click.Context,
    base: str | None,
    lora: Path,
    output: Path | None,
    replay: bool | None,
    skip_validation: bool,
    as_json: bool,
) -> None:
    """
    Merge a LoRA adapter into its base model and validate the result.

    \b
    The merged model must reproduce base+adapter outputs (merge-fidelity check).
    With replay enabled, a short full fine-tune on recent resolved conversations
    follows, gated on anchor-set loss. The new model is registered and can be
    used with `livemodels chat --model <output>`.
    """
    from livemodels.consolidation.pipeline import ConsolidationConfig, ConsolidationPipeline
    from livemodels.core.events import EventBus
    from livemodels.inference.lora_manager import adapter_base_model, validate_adapter_dir
    from livemodels.storage.models_registry import ModelRegistry
    from livemodels.storage.training_runs import TrainingRunRepository
    from livemodels.training import builders

    config = get_config(ctx)
    validate_adapter_dir(lora)
    base = base or adapter_base_model(lora) or config.model.model_path
    output = output or config.storage.models_dir / f"merged-{datetime.now():%Y%m%d-%H%M%S}"
    replay_ratio = config.consolidation.replay_ratio
    if replay is False:
        replay_ratio = 0.0
    elif replay is True and replay_ratio == 0:
        replay_ratio = 0.3

    if not as_json:
        console.print(Panel.fit("[bold]Consolidation[/bold]"))
        console.print(f"  base:    {base}\n  adapter: {lora}\n  output:  {output}")
        console.print(f"  replay:  {'ratio ' + str(replay_ratio) if replay_ratio else 'off'}")
        console.print(
            f"  checks:  {'SKIPPED' if skip_validation else 'merge fidelity' + (' + anchors' if replay_ratio else '')}"
        )
    if not confirm(ctx, "Proceed?", default=True):
        return

    async def _run() -> dict[str, Any]:
        replay_examples = await _replay_examples(config) if replay_ratio else []
        events = EventBus()
        if not as_json:
            events.subscribe("*", lambda e: console.print(f"  [dim]{e.type}[/dim] {e.data or ''}"))
        registry = ModelRegistry(config.storage.db_url, config.storage.models_dir)
        runs = TrainingRunRepository(config.storage.db_url)
        await registry.initialize()
        await runs.initialize()
        pipeline = ConsolidationPipeline(
            registry,
            events,
            ConsolidationConfig(
                replay_ratio=replay_ratio,
                consolidation_learning_rate=config.consolidation.consolidation_learning_rate,
                consolidation_epochs=config.consolidation.consolidation_epochs,
                batch_size=config.consolidation.consolidation_batch_size,
                max_seq_length=config.consolidation.consolidation_max_seq_length,
                train_on_inputs=config.consolidation.consolidation_train_on_inputs,
                enable_validation=not skip_validation,
                merge_max_logit_diff=config.evaluation.merge_max_logit_diff,
                merge_min_top1_agreement=config.evaluation.merge_min_top1_agreement,
                save_dtype=config.consolidation.save_dtype,
                max_anchor_regression=config.evaluation.max_anchor_regression,
                chat_format=builders.chat_format(config),
            ),
            load_options=builders.load_options(config),
        )
        run_id = await runs.create_run(
            run_type="consolidation",
            status="started",
            base_model_path=base,
            output_path=str(output),
        )
        try:
            from livemodels.evaluation.runner import default_eval_examples

            result = await pipeline.consolidate(
                base,
                lora,
                output,
                replay_examples=replay_examples,
                probe_examples=default_eval_examples(lora) or replay_examples,
            )
            await runs.update_run(
                run_id,
                status="completed" if result.success else "failed",
                metrics=result.metrics,
                error=None if result.success else result.reason,
                completed_at=datetime.now(),
            )
            return {
                "success": result.success,
                "version": result.new_version,
                "reason": result.reason,
                "output": str(output),
                "metrics": result.metrics,
            }
        finally:
            await registry.close()
            await runs.close()

    summary = run_async(_run())
    if as_json:
        print_json(summary)
    elif summary["success"]:
        fid = summary["metrics"].get("merge_fidelity", {})
        console.print(
            f"\n[green]✓ consolidated[/green] -> {summary['output']} (version {summary['version']})"
        )
        if fid.get("max_abs_logit_diff") is not None:
            console.print(
                f"  merge fidelity (fp32): max |Δlogit| {fid['max_abs_logit_diff']:.4f} over {fid['probes']} probes"
            )
            if "saved_top1_agreement" in fid:
                console.print(
                    f"  saved as {fid['saved_dtype']}: next-token agreement {fid['saved_top1_agreement']:.1%}, "
                    f"max |Δlogit| {fid['saved_max_abs_logit_diff']:.3f}"
                )
        console.print(f"  next: livemodels chat --model {summary['output']}")
    else:
        console.print(f"\n[red]✗ consolidation failed:[/red] {summary['reason']}")
    if not summary["success"]:
        raise SystemExit(1)


async def _replay_examples(config: Config) -> list[Any]:
    """Recent resolved, safety-processed, filtered examples for replay."""
    from livemodels.storage.conversations import ConversationRepository
    from livemodels.training import builders
    from livemodels.training.safety import build_safety_processor

    storage = ConversationRepository(config.storage.db_url)
    await storage.initialize()
    try:
        conversations = await storage.list_for_training(outcome="resolved")
    finally:
        await storage.close()
    formatter = builders.formatter(config)
    examples = [ex for conv in conversations for ex in formatter.format_conversation(conv)]
    safety = build_safety_processor(config)
    if safety:
        examples = [
            o.example for o in safety.process_examples(examples).outcomes if o.example is not None
        ]
    return builders.filter_pipeline(config).apply(examples)


@consolidate.command("status")
@click.pass_context
def consolidate_status(ctx: click.Context) -> None:
    """
    Show consolidation status and saturation metrics.

    Displays whether current LoRA needs consolidation based on
    saturation detection signals.
    """
    from livemodels.storage.training_runs import TrainingRunRepository
    from livemodels.storage.training_state import TrainingStateRepository
    from livemodels.training.queue import SQLiteTrainingQueue

    config: Config = ctx.obj["config"]

    console.print()
    console.print(Panel.fit("[bold blue]Consolidation Status[/bold blue]"))
    console.print()

    async def get_status() -> Any:
        queue = SQLiteTrainingQueue(config.storage.db_url)
        runs = TrainingRunRepository(config.storage.db_url)
        state = TrainingStateRepository(config.storage.db_url)
        await queue.initialize()
        await runs.initialize()
        await state.initialize()
        try:
            queue_stats = await queue.get_stats()
            recent_runs = await runs.list_runs(limit=200)
            last_training = await state.get_last_training()
            return queue_stats, recent_runs, last_training
        finally:
            await queue.close()
            await runs.close()
            await state.close()

    queue_stats, recent_runs, last_training = run_async(get_status())
    last_consolidation = next(
        (
            run
            for run in recent_runs
            if run.run_type == "consolidation" and run.status == "completed"
        ),
        None,
    )
    completed_training_runs = [
        run
        for run in recent_runs
        if run.run_type in {"sft", "dpo", "auto_sft"} and run.status == "completed"
    ]
    if last_consolidation:
        runs_since_consolidation = [
            run for run in completed_training_runs if run.created_at > last_consolidation.created_at
        ]
        days_since_consolidation = (datetime.now() - last_consolidation.created_at).days
    else:
        runs_since_consolidation = completed_training_runs
        days_since_consolidation = None

    console.print(f"Queue pending examples: {queue_stats.get('pending_size', 0)}")
    console.print(
        f"Completed training runs tracked: {len(completed_training_runs)} (since last consolidation: {len(runs_since_consolidation)})"
    )

    if last_training:
        console.print(f"Last training: {last_training.isoformat()}")
    else:
        console.print("Last training: (none recorded)")

    if last_consolidation:
        console.print(f"Last consolidation: {last_consolidation.created_at.isoformat()}")
        console.print(f"Days since last consolidation: {days_since_consolidation}")
    else:
        console.print("Last consolidation: (none recorded)")

    console.print()

    is_saturated = False
    reason = "not_saturated"

    if last_consolidation is None and runs_since_consolidation:
        is_saturated = True
        reason = "no_consolidation_recorded"
    elif (
        days_since_consolidation is not None
        and days_since_consolidation >= config.consolidation.max_days_without_consolidation
    ):
        is_saturated = True
        reason = (
            f"time_exceeded ({days_since_consolidation} days >= "
            f"{config.consolidation.max_days_without_consolidation})"
        )
    elif len(runs_since_consolidation) >= 10:
        is_saturated = True
        reason = f"many_training_cycles_since_consolidation ({len(runs_since_consolidation)})"

    if is_saturated:
        console.print("[bold yellow]⚠ Consolidation recommended[/bold yellow]")
        console.print(f"  Reason: {reason}")
        console.print()
        console.print(
            "Run: livemodels consolidate merge --base <base> --lora <lora> --output <out>"
        )
    else:
        console.print("[bold green]✓ LoRA healthy[/bold green]")
        console.print(f"  Status: {reason}")
