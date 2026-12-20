"""``livemodels train``: SFT / DPO adapter training from stored conversations."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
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
    render_evaluation,
    run_async,
)
from livemodels.config import Config
from livemodels.training import builders
from livemodels.training.formatter import ChatFormat, TrainingExample
from livemodels.training.lineage import (
    build_training_lineage_artifact,
    write_training_lineage_artifact,
)


@click.group()
def train() -> None:
    """
    Train LoRA adapters.

    \b
    sft  Supervised fine-tuning on your conversations (corrections replace the
         original reply; negative-rated replies can be excluded).
    dpo  Preference optimization on approved pairs (see `livemodels prefs`).
    """


def _default_output(config: Config, kind: str) -> Path:
    return config.storage.loras_dir / f"{kind}-{datetime.now():%Y%m%d-%H%M%S}"


# ------------------------------------------------------------------------- sft


async def collect_sft_examples(
    config: Config,
    *,
    since: datetime | None,
    positive_only: bool,
    resolved_only: bool,
    fmt: ChatFormat,
) -> tuple[list[TrainingExample], list[TrainingExample], dict[str, Any]]:
    """Load conversations -> format -> safety -> filters -> selection."""
    from livemodels.storage.conversations import ConversationRepository
    from livemodels.training.filters import FeedbackFilter, OutcomeFilter
    from livemodels.training.formatter import TrainingFormatter
    from livemodels.training.safety import build_safety_processor
    from livemodels.training.selection import build_example_selector

    storage = ConversationRepository(config.storage.db_url)
    await storage.initialize()
    try:
        conversations = await storage.list_for_training(
            since=since, outcome="resolved" if resolved_only else None
        )
    finally:
        await storage.close()

    formatter = TrainingFormatter(format=fmt, max_context_turns=config.training.max_context_turns)
    all_examples = [ex for conv in conversations for ex in formatter.format_conversation(conv)]
    stats: dict[str, Any] = {"conversations": len(conversations), "formatted": len(all_examples)}

    examples = all_examples
    safety = build_safety_processor(config)
    if safety and examples:
        result = safety.process_examples(examples)
        examples = [o.example for o in result.outcomes if o.example is not None]
        stats.update(safety_blocked=result.blocked, safety_redacted=result.redacted)

    pipeline = builders.filter_pipeline(config)
    if positive_only:
        pipeline.filters.append(FeedbackFilter(require_positive=True, allow_corrections=True))
    if resolved_only:
        pipeline.filters.append(OutcomeFilter(require_resolved=True))
    stats["filters"] = pipeline.get_filter_stats(examples) if examples else {}
    filtered = pipeline.apply(examples)

    selector = build_example_selector(config.selection)
    if selector and filtered:
        selection = selector.select(filtered)
        filtered = selection.selected
        stats["selected"] = selection.stats.selected
    stats["final"] = len(filtered)
    return all_examples, filtered, stats


@train.command("sft")
@click.option("--model", "-m", help="Base model (default: model.model_path).")
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    help="Output dir (default: <loras_dir>/sft-<time>).",
)
@click.option(
    "--data",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Train from a JSONL file ({messages, response} rows) instead of the database.",
)
@click.option(
    "--since",
    type=click.DateTime(formats=["%Y-%m-%d"]),
    help="Only conversations since YYYY-MM-DD.",
)
@click.option(
    "--positive-only", is_flag=True, help="Only positively-rated replies (and corrections)."
)
@click.option("--resolved-only", is_flag=True, help="Only resolved conversations.")
@click.option(
    "--resume",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Continue training this adapter.",
)
@click.option("--rank", "-r", type=int, help="LoRA rank (default: training.lora_rank).")
@click.option("--epochs", "-e", type=int, help="Epochs (default: training.epochs).")
@click.option("--batch-size", "-b", type=int, help="Per-device batch size.")
@click.option("--lr", "learning_rate", type=float, help="Learning rate.")
@click.option(
    "--format",
    "fmt",
    type=click.Choice([f.value for f in ChatFormat]),
    help="Prompt format (default: training.chat_format; 'auto' = model chat template).",
)
@click.option("--train-on-inputs", is_flag=True, help="Also compute loss on prompt tokens.")
@click.option("--no-eval", is_flag=True, help="Skip post-training evaluation.")
@click.option("--promote", is_flag=True, help="Promote the adapter if it passes evaluation.")
@click.option("--dry-run", is_flag=True, help="Show the data that would be used, then exit.")
@click.option("--json", "as_json", is_flag=True, help="Print a JSON summary at the end.")
@click.pass_context
@friendly_errors
def train_sft(
    ctx: click.Context,
    model: str | None,
    output: Path | None,
    data: Path | None,
    since: datetime | None,
    positive_only: bool,
    resolved_only: bool,
    resume: Path | None,
    rank: int | None,
    epochs: int | None,
    batch_size: int | None,
    learning_rate: float | None,
    fmt: str | None,
    train_on_inputs: bool,
    no_eval: bool,
    promote: bool,
    dry_run: bool,
    as_json: bool,
) -> None:
    """
    Train a LoRA adapter with supervised fine-tuning.

    \b
    Examples:
      livemodels train sft                         # all stored conversations
      livemodels train sft --positive-only --promote
      livemodels train sft --data examples.jsonl -o ./my-lora
      livemodels train sft --dry-run
    """
    from livemodels.evaluation import read_examples_jsonl
    from livemodels.storage.training_runs import TrainingRunRepository
    from livemodels.training.lora_trainer import LoRATrainer

    config = get_config(ctx)
    model = model or config.model.model_path
    chat_format = ChatFormat(fmt) if fmt else builders.chat_format(config)
    output = output or _default_output(config, "sft")

    if not as_json:
        console.print(Panel.fit("[bold]LiveModels SFT[/bold]"))
    if data is not None:
        examples = read_examples_jsonl(data, source_tag="file")
        all_examples, stats = examples, {"source": str(data), "final": len(examples)}
    else:
        all_examples, examples, stats = run_async(
            collect_sft_examples(
                config,
                since=since,
                positive_only=positive_only,
                resolved_only=resolved_only,
                fmt=chat_format,
            )
        )
        if not as_json:
            _print_data_stats(stats)

    if not examples:
        raise click.ClickException(
            "No training examples. Chat first (`livemodels chat`), relax filters, or pass --data."
        )

    tc = builders.training_config(
        config, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate
    )
    if not as_json:
        console.print(
            f"\nmodel={model}  examples={len(examples)}  rank={rank or config.training.lora_rank}  "
            f"epochs={tc.epochs}  batch={tc.batch_size}  lr={tc.learning_rate}  format={chat_format.value}"
        )
        console.print(f"output={output}")
    if dry_run:
        console.print("[yellow]Dry run: not training.[/yellow]")
        return
    if not confirm(ctx, "Start training?", default=True):
        return

    trainer = LoRATrainer(
        base_model_path=model,
        output_dir=output,
        lora_config=builders.lora_config(config, rank=rank),
        training_config=tc,
        chat_format=chat_format,
        train_on_inputs=train_on_inputs or config.training.train_on_inputs,
        load_options=builders.load_options(config, for_training=True),
    )

    def progress(step: int, total: int, logs: dict[str, Any]) -> None:
        if "loss" in logs and not as_json:
            console.print(f"  step {step}/{total}  loss={logs['loss']:.4f}")

    async def _run() -> dict[str, Any]:
        runs = TrainingRunRepository(config.storage.db_url)
        await runs.initialize()
        run_id = await runs.create_run(
            run_type="sft",
            status="started",
            base_model_path=model,
            examples_total=len(all_examples),
            examples_used=len(examples),
        )
        try:
            result = trainer.train_sft(
                examples,
                progress_callback=progress,
                resume_from_lora=resume,
                evaluation=builders.evaluation_plan(
                    config, baseline_lora=resume, enabled=not no_eval
                ),
            )
            status = "completed" if result.validation_passed else "validation_failed"
            completed = datetime.now()
            await runs.update_run(
                run_id,
                status=status,
                output_path=str(result.output_dir),
                metrics=result.metrics,
                validation_metrics=result.validation or {},
                completed_at=completed,
            )
            write_training_lineage_artifact(
                result.output_dir,
                build_training_lineage_artifact(
                    run_id=run_id,
                    run_type="sft",
                    status=status,
                    base_model_path=model,
                    output_path=str(result.output_dir),
                    examples_total=len(all_examples),
                    examples_used=len(examples),
                    metrics=result.metrics,
                    validation_metrics=result.validation or {},
                    extra_metadata={
                        "chat_format": chat_format.value,
                        "data": str(data) if data else "database",
                        "since": since.isoformat() if since else None,
                        "positive_only": positive_only,
                        "resolved_only": resolved_only,
                        "resumed_from": str(resume) if resume else None,
                    },
                    completed_at=completed,
                ),
            )
            promoted = False
            if promote and result.validation_passed:
                from livemodels.storage.training_state import TrainingStateRepository
                from livemodels.training.adapters import AdapterRegistry

                state = TrainingStateRepository(config.storage.db_url)
                await state.initialize()
                try:
                    await AdapterRegistry(state).promote(
                        result.output_dir,
                        source="cli",
                        evaluation={"passed": True, "run_id": run_id},
                    )
                    promoted = True
                finally:
                    await state.close()
            return {
                "run_id": run_id,
                "status": status,
                "output_dir": str(result.output_dir),
                "metrics": result.metrics,
                "evaluation": result.validation,
                "promoted": promoted,
            }
        except Exception as exc:
            await runs.update_run(
                run_id, status="failed", error=str(exc), completed_at=datetime.now()
            )
            raise
        finally:
            trainer.cleanup()
            await runs.close()

    summary = run_async(_run())
    if as_json:
        print_json(summary)
        return
    console.print(f"\n[green]✓ Training complete[/green] -> {summary['output_dir']}")
    m = summary["metrics"]
    if "first_logged_loss" in m:
        console.print(
            f"  train loss {m['first_logged_loss']:.4f} -> {m['last_logged_loss']:.4f}  ({m.get('precision')})"
        )
    if summary["evaluation"]:
        render_evaluation(summary["evaluation"], title="Post-training evaluation")
    if summary["promoted"]:
        console.print("[green]✓ promoted[/green] (default adapter for chat/serve/worker)")
    elif promote:
        console.print("[yellow]Not promoted: evaluation failed.[/yellow]")
    console.print(f"\nTry it: [cyan]livemodels chat --lora {summary['output_dir']}[/cyan]")


def _print_data_stats(stats: dict[str, Any]) -> None:
    console.print(
        f"conversations={stats['conversations']}  formatted={stats['formatted']}  "
        f"safety blocked={stats.get('safety_blocked', 0)} redacted={stats.get('safety_redacted', 0)}"
    )
    if stats.get("filters"):
        table = Table(title="Filters")
        for col in ("filter", "passed", "failed", "pass rate"):
            table.add_column(col)
        for name, s in stats["filters"].items():
            table.add_row(name, str(s["passed"]), str(s["failed"]), f"{s['pass_rate']:.0%}")
        console.print(table)
    console.print(f"usable examples: [cyan]{stats['final']}[/cyan]")


# ------------------------------------------------------------------------- dpo


@train.command("dpo")
@click.option("--model", "-m", help="Base model (default: model.model_path).")
@click.option(
    "--output",
    "-o",
    type=click.Path(path_type=Path),
    help="Output dir (default: <loras_dir>/dpo-<time>).",
)
@click.option("--rank", "-r", type=int, help="LoRA rank.")
@click.option("--epochs", "-e", type=int, default=1, show_default=True)
@click.option("--batch-size", "-b", type=int, default=2, show_default=True)
@click.option("--beta", type=float, help="DPO beta (default: training.dpo_beta).")
@click.option(
    "--lr", "learning_rate", type=float, help="Learning rate (default: training.dpo_learning_rate)."
)
@click.option("--use-pending", is_flag=True, help="Also train on pending (unreviewed) pairs.")
@click.option("--tag", "include_tags", multiple=True, help="Only pairs with this tag (repeatable).")
@click.option("--exclude-tag", "exclude_tags", multiple=True, help="Skip pairs with this tag.")
@click.option("--match-all-tags", is_flag=True, help="Require all --tag values.")
@click.option("--no-eval", is_flag=True, help="Skip post-training anchor/smoke evaluation.")
@click.option("--dry-run", is_flag=True)
@click.pass_context
@friendly_errors
def train_dpo(
    ctx: click.Context,
    model: str | None,
    output: Path | None,
    rank: int | None,
    epochs: int,
    batch_size: int,
    beta: float | None,
    learning_rate: float | None,
    use_pending: bool,
    include_tags: tuple[str, ...],
    exclude_tags: tuple[str, ...],
    match_all_tags: bool,
    no_eval: bool,
    dry_run: bool,
) -> None:
    """Train a LoRA adapter with DPO on approved preference pairs."""
    from livemodels.storage.training_data import TrainingDataRepository
    from livemodels.storage.training_runs import TrainingRunRepository
    from livemodels.training.dpo_trainer import DPOConfig, DPOLoRATrainer, DPOTrainingConfig
    from livemodels.training.safety import SafetyAction, build_safety_processor

    config = get_config(ctx)
    model = model or config.model.model_path
    output = output or _default_output(config, "dpo")
    beta = beta if beta is not None else config.training.dpo_beta

    async def _load_pairs() -> list[Any]:
        repo = TrainingDataRepository(config.storage.db_url)
        await repo.initialize()
        try:
            include = set(include_tags) or None
            exclude = set(exclude_tags) or None
            pairs = await repo.get_pairs(
                status="approved",
                include_tags=include,
                exclude_tags=exclude,
                match_all=match_all_tags,
            )
            if use_pending:
                pairs += await repo.get_pairs(
                    status="pending",
                    include_tags=include,
                    exclude_tags=exclude,
                    match_all=match_all_tags,
                )
            return pairs
        finally:
            await repo.close()

    pairs = run_async(_load_pairs())
    safety = build_safety_processor(config)
    if safety:
        kept = []
        for pair in pairs:
            action, prompt, chosen, rejected, meta, _ = safety.process_preference_pair(
                pair.prompt, pair.chosen, pair.rejected, pair.metadata
            )
            if action == SafetyAction.BLOCK:
                continue
            pair.prompt, pair.chosen, pair.rejected, pair.metadata = prompt, chosen, rejected, meta
            kept.append(pair)
        if len(kept) != len(pairs):
            console.print(f"safety removed {len(pairs) - len(kept)} pairs")
        pairs = kept
    console.print(
        f"pairs: [cyan]{len(pairs)}[/cyan] ({'approved+pending' if use_pending else 'approved'})"
    )
    if not pairs:
        raise click.ClickException(
            "No preference pairs. Run `livemodels prefs sync`, review, then `livemodels prefs approve`."
        )
    if dry_run:
        console.print("[yellow]Dry run: not training.[/yellow]")
        return
    console.print(f"model={model} beta={beta} epochs={epochs} output={output}")
    if not confirm(ctx, "Start DPO training?", default=True):
        return

    trainer = DPOLoRATrainer(
        base_model_path=model,
        output_dir=output,
        lora_config=builders.lora_config(config, rank=rank),
        dpo_config=DPOConfig(beta=beta, max_length=config.training.max_seq_length),
        training_config=DPOTrainingConfig(
            batch_size=batch_size,
            epochs=epochs,
            learning_rate=learning_rate or config.training.dpo_learning_rate,
            precision=config.training.precision,
            seed=config.training.seed,
        ),
        load_options=builders.load_options(config, for_training=True),
    )

    async def _run() -> dict[str, Any]:
        runs = TrainingRunRepository(config.storage.db_url)
        await runs.initialize()
        run_id = await runs.create_run(
            run_type="dpo", status="started", base_model_path=model, pairs_total=len(pairs)
        )
        try:
            result = trainer.train_dpo(pairs)
            evaluation = None
            if not no_eval:
                from livemodels.evaluation.runner import evaluate_adapter

                report = evaluate_adapter(
                    result.output_dir,
                    examples=[],
                    base_model=model,
                    anchors=config.evaluation.anchors,
                    chat_format=builders.chat_format(config),
                    load_options=builders.load_options(config),
                    options=builders.evaluation_options(config),
                )
                report.write_json(result.output_dir / "livemodels_eval.json")
                evaluation = report.to_dict()
            status = "completed" if not evaluation or evaluation["passed"] else "validation_failed"
            completed = datetime.now()
            await runs.update_run(
                run_id,
                status=status,
                output_path=str(result.output_dir),
                metrics=result.metrics,
                validation_metrics=evaluation or {},
                completed_at=completed,
            )
            write_training_lineage_artifact(
                result.output_dir,
                build_training_lineage_artifact(
                    run_id=run_id,
                    run_type="dpo",
                    status=status,
                    base_model_path=model,
                    output_path=str(result.output_dir),
                    pairs_total=len(pairs),
                    metrics=result.metrics,
                    validation_metrics=evaluation or {},
                    extra_metadata={
                        "beta": beta,
                        "use_pending": use_pending,
                        "include_tags": list(include_tags),
                        "exclude_tags": list(exclude_tags),
                    },
                    completed_at=completed,
                ),
            )
            return {
                "output_dir": str(result.output_dir),
                "metrics": result.metrics,
                "evaluation": evaluation,
            }
        except Exception as exc:
            await runs.update_run(
                run_id, status="failed", error=str(exc), completed_at=datetime.now()
            )
            raise
        finally:
            await runs.close()

    summary = run_async(_run())
    console.print(f"\n[green]✓ DPO complete[/green] -> {summary['output_dir']}")
    acc = summary["metrics"].get("last_rewards_accuracies")
    if acc is not None:
        console.print(f"  train reward accuracy: {acc:.0%} (chosen preferred over rejected)")
    if summary["evaluation"]:
        render_evaluation(summary["evaluation"], title="Post-training evaluation (anchors/smoke)")


# ------------------------------------------------------------------------ runs


@train.command("runs")
@click.option("--limit", "-n", type=int, default=20, show_default=True)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
@friendly_errors
def train_runs(ctx: click.Context, limit: int, as_json: bool) -> None:
    """List recent training runs."""
    from livemodels.storage.training_runs import TrainingRunRepository

    config = get_config(ctx)

    async def _list() -> list[Any]:
        repo = TrainingRunRepository(config.storage.db_url)
        await repo.initialize()
        try:
            return await repo.list_runs(limit=limit)
        finally:
            await repo.close()

    runs = run_async(_list())
    if as_json:
        print_json([r.__dict__ for r in runs])
        return
    table = Table(title="Training runs")
    for col in ("run", "type", "status", "used", "eval", "created", "output"):
        table.add_column(col)
    for r in runs:
        passed = r.validation_metrics.get("passed") if r.validation_metrics else None
        table.add_row(
            r.run_id[:8],
            r.run_type,
            r.status,
            str(r.examples_used if r.examples_used is not None else r.pairs_total or "-"),
            "-" if passed is None else ("pass" if passed else "fail"),
            r.created_at.strftime("%Y-%m-%d %H:%M"),
            r.output_path or "-",
        )
    console.print(table if runs else "No training runs yet.")


@train.command("show")
@click.argument("run_id")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
@friendly_errors
def train_show(ctx: click.Context, run_id: str, as_json: bool) -> None:
    """Show one training run (id or unique prefix), including its evaluation."""
    from livemodels.storage.training_runs import TrainingRunRepository

    config = get_config(ctx)

    async def _get() -> Any:
        repo = TrainingRunRepository(config.storage.db_url)
        await repo.initialize()
        try:
            return await repo.get_run(run_id)
        finally:
            await repo.close()

    run = run_async(_get())
    if run is None:
        raise click.ClickException(f"No unique run matching {run_id!r}")
    if as_json:
        print_json(run.__dict__)
        return
    console.print(f"[bold]{run.run_id}[/bold]  {run.run_type}  {run.status}")
    console.print(f"  created {run.created_at}  completed {run.completed_at or '-'}")
    console.print(f"  output  {run.output_path or '-'}")
    if run.error:
        console.print(f"  [red]error[/red] {run.error}")
    for key in (
        "train_loss",
        "first_logged_loss",
        "last_logged_loss",
        "train_runtime",
        "precision",
    ):
        if key in run.metrics:
            console.print(f"  {key}: {run.metrics[key]}")
    if run.validation_metrics.get("checks"):
        render_evaluation(run.validation_metrics)
