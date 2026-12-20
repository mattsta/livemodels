"""``livemodels eval``: measure whether an adapter is better than its baseline."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import click

from livemodels.cli.common import (
    console,
    friendly_errors,
    get_config,
    print_json,
    render_evaluation,
    run_async,
)
from livemodels.config import Config
from livemodels.training.formatter import TrainingExample

EXIT_GATE_FAILED = 3


@click.command("eval")
@click.option(
    "--adapter",
    "-a",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Candidate LoRA adapter directory.",
)
@click.option(
    "--baseline",
    "-b",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Compare against this adapter instead of the base model.",
)
@click.option("--model", "-m", help="Base model (default: from adapter_config.json).")
@click.option(
    "--data",
    "-d",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="JSONL eval set ({messages, response} rows). Default: the adapter's saved holdout.",
)
@click.option(
    "--from-db",
    is_flag=True,
    help="Evaluate on recent stored conversations (beware: may overlap training data).",
)
@click.option("--since", help="With --from-db: only conversations since YYYY-MM-DD.")
@click.option("--limit", type=int, default=200, show_default=True, help="Max eval examples.")
@click.option("--anchors", help='Anchor set: "builtin", "none", or a JSONL path (default: config).')
@click.option(
    "--report",
    "report_path",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write the JSON report here (default: <adapter>/livemodels_eval.json).",
)
@click.option("--json", "as_json", is_flag=True, help="Print the JSON report to stdout.")
@click.option("--no-fail", is_flag=True, help="Exit 0 even if the gate fails.")
@click.pass_context
@friendly_errors
def eval_cmd(
    ctx: click.Context,
    adapter: Path,
    baseline: Path | None,
    model: str | None,
    data: Path | None,
    from_db: bool,
    since: str | None,
    limit: int,
    anchors: str | None,
    report_path: Path | None,
    as_json: bool,
    no_fail: bool,
) -> None:
    """
    Evaluate an adapter: held-out loss, forgetting (anchor set), and smoke checks.

    \b
    Held-out loss compares the candidate to the baseline (base model, or
    --baseline) on examples the candidate did not train on. By default that is
    the holdout split `livemodels train sft` saved next to the adapter.
    Anchor loss compares to the base model on general prompts to catch
    catastrophic forgetting. Thresholds come from the `evaluation:` config.

    \b
    Exit codes: 0 = gate passed, 3 = gate failed, 1 = error.
    """
    from livemodels.evaluation import REPORT_FILENAME, read_examples_jsonl
    from livemodels.evaluation.runner import default_eval_examples, evaluate_adapter
    from livemodels.training import builders

    config = get_config(ctx)
    if data is not None:
        examples = read_examples_jsonl(data)
        source = str(data)
    elif from_db:
        examples = run_async(_examples_from_db(config, since, limit))
        source = "database"
    else:
        examples = default_eval_examples(adapter)
        source = "adapter holdout"
        if not examples:
            console.print(
                "[yellow]No saved holdout next to this adapter; only anchor and smoke checks "
                "will run.[/yellow] Pass --data FILE.jsonl or --from-db for a held-out set."
            )
    examples = examples[:limit]

    if not as_json:
        console.print(
            f"Evaluating [cyan]{adapter}[/cyan] on {len(examples)} examples ({source}) "
            f"vs {'[cyan]' + str(baseline) + '[/cyan]' if baseline else 'base model'}..."
        )
    report = evaluate_adapter(
        adapter,
        examples=examples,
        baseline=baseline,
        base_model=model,
        anchors=anchors if anchors is not None else config.evaluation.anchors,
        chat_format=builders.chat_format(config),
        load_options=builders.load_options(config),
        options=builders.evaluation_options(config),
        metadata={"eval_source": source, "evaluated_at": datetime.now().isoformat()},
    )
    out = report.write_json(report_path or adapter / REPORT_FILENAME)
    data_dict = report.to_dict()
    if as_json:
        print_json(data_dict)
    else:
        render_evaluation(data_dict, title=f"Evaluation of {adapter.name}")
        console.print(f"\nReport: {out}")
    if not report.passed and not no_fail:
        sys.exit(EXIT_GATE_FAILED)


async def _examples_from_db(config: Config, since: str | None, limit: int) -> list[TrainingExample]:
    from livemodels.storage.conversations import ConversationRepository
    from livemodels.training import builders

    repo = ConversationRepository(config.storage.db_url)
    await repo.initialize()
    try:
        since_dt = datetime.fromisoformat(since) if since else None
        conversations = await repo.list_for_training(since=since_dt, limit=limit)
    finally:
        await repo.close()
    formatter = builders.formatter(config)
    examples = [ex for conv in conversations for ex in formatter.format_conversation(conv)]
    return examples[-limit:]
