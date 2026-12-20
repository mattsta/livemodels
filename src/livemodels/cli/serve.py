"""``livemodels serve``: OpenAI-compatible HTTP API."""

from __future__ import annotations

from pathlib import Path

import click

from livemodels.cli.common import console, friendly_errors, get_config

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}


@click.command()
@click.option(
    "--host",
    default="127.0.0.1",
    show_default=True,
    help="Bind address (0.0.0.0 exposes the server).",
)
@click.option("--port", "-p", default=8000, show_default=True, type=int)
@click.option(
    "--engine", type=click.Choice(["transformers", "vllm"]), help="Override model.engine."
)
@click.option("--model", "-m", help="Override model.model_path.")
@click.option(
    "--lora",
    type=click.Path(exists=True, file_okay=False),
    help="Default adapter (overrides the promoted one).",
)
@click.option(
    "--auto-train", is_flag=True, help="Run the training worker inside the server process."
)
@click.option(
    "--no-warmup", is_flag=True, help="Load the model on first request instead of at startup."
)
@click.option(
    "--persona-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Extra personas (YAML).",
)
@click.option(
    "--lora-file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="LoRA variants for routing (YAML).",
)
@click.pass_context
@friendly_errors
def serve(
    ctx: click.Context,
    host: str,
    port: int,
    engine: str | None,
    model: str | None,
    lora: str | None,
    auto_train: bool,
    no_warmup: bool,
    persona_file: Path | None,
    lora_file: Path | None,
) -> None:
    """
    Start the API server.

    \b
    Endpoints (see docs/API.md):
      POST /v1/chat/completions     OpenAI-compatible chat (streaming supported)
      POST /v1/conversations/{cid}/messages/{mid}/feedback
      GET  /v1/models, /v1/status, /v1/worker/status
      GET  /healthz (liveness), /readyz (model loaded), /metrics (Prometheus)
      Interactive docs at /docs

    Newly promoted adapters (from a separate `livemodels worker run`, or
    `livemodels adapters promote`) are picked up automatically.
    """
    import uvicorn

    from livemodels.server.api import create_app

    config = get_config(ctx)
    if model:
        config.model.model_path = model
    if engine:
        config.model.engine = engine  # type: ignore[assignment]

    if host not in _LOCAL_HOSTS and not config.api.require_api_key:
        console.print(
            "[yellow]Warning:[/yellow] binding to a non-local address without API keys. "
            "Set api.require_api_key and api.api_keys for anything reachable by others."
        )
    console.print(
        f"[bold]LiveModels API[/bold] on http://{host}:{port}  model={config.model.model_path}"
    )
    console.print(
        f"  docs: http://{host}:{port}/docs   auto-train: {'on' if auto_train or config.training.auto_train else 'off'}"
    )

    app = create_app(
        config,
        auto_train=auto_train,
        persona_file=persona_file,
        lora_file=lora_file,
        default_lora=lora,
        warmup=not no_warmup,
    )
    uvicorn.run(app, host=host, port=port, log_config=None, access_log=False)
