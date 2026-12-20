"""``livemodels config``: inspect, validate and scaffold configuration."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import click
import yaml

from livemodels.cli.common import console, print_json
from livemodels.config import Config, _migrate_legacy, read_yaml_config

STARTER = """\
# LiveModels configuration. Every key is optional; see docs/CONFIGURATION.md.
# Environment variables override this file: LIVEMODELS_<SECTION>__<KEY>.

model:
  model_path: {model}
  device: auto            # auto | cuda | mps | cpu
  dtype: auto             # auto | bfloat16 | float16 | float32
  max_tokens: 512

storage:
  data_dir: ./livemodels-data

training:
  chat_format: auto       # use the model's own chat template (recommended)
  precision: auto         # bf16 AMP on CUDA, fp32 on MPS/CPU
  quantization: none      # 4bit/8bit need CUDA + `pip install 'livemodels[quant]'`
  lora_rank: 16
  epochs: 3
  # Always-on learning: queue replies and train in the background
  auto_enqueue: false
  auto_train: false
  trigger_type: data_volume
  min_examples_for_training: 50

evaluation:
  enabled: true
  gate_promotion: true    # the worker only promotes adapters that pass
  max_holdout_regression: 0.02
  max_anchor_regression: 0.10

filter:
  enable_safety_filter: true
  pii_action: redact      # allow | redact | block

api:
  require_api_key: false
  api_keys: []

logging:
  level: INFO
  format: console         # console | json
"""


@click.group("config")
def config_group() -> None:
    """Inspect and validate configuration."""


@config_group.command("show")
@click.option("--section", "-s", help="Only show one section (e.g. training).")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def show(ctx: click.Context, section: str | None, as_json: bool) -> None:
    """Print the effective configuration (defaults + file + env; secrets masked)."""
    config: Config = ctx.find_root().obj["config"]
    data: dict[str, Any] = config.redacted_dict()
    if section:
        if section not in data:
            raise click.BadParameter(f"unknown section {section!r}; choose from {', '.join(data)}")
        data = {section: data[section]}
    if as_json:
        print_json(data)
    else:
        click.echo(yaml.safe_dump(data, sort_keys=False, default_flow_style=False))


@config_group.command("validate")
@click.argument("path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def validate(path: Path) -> None:
    """Validate a YAML config file (exit 1 on errors)."""
    try:
        data = read_yaml_config(path)
        notes = _migrate_legacy(data)
        Config(**data)
    except Exception as exc:
        console.print(f"[red]✗ {path}[/red]\n{exc}")
        sys.exit(1)
    for note in notes:
        console.print(f"[yellow]legacy key:[/yellow] {note}")
    console.print(f"[green]✓ {path} is valid[/green]")


@config_group.command("init")
@click.argument("path", type=click.Path(dir_okay=False, path_type=Path), default="livemodels.yaml")
@click.option("--model", default=None, help="Base model to put in the file.")
@click.option("--force", is_flag=True, help="Overwrite an existing file.")
def init_config(path: Path, model: str | None, force: bool) -> None:
    """Write a commented starter config (default: ./livemodels.yaml)."""
    from livemodels.config import DEFAULT_MODEL

    if path.exists() and not force:
        raise click.UsageError(f"{path} exists (use --force to overwrite)")
    path.write_text(STARTER.format(model=model or DEFAULT_MODEL))
    console.print(f"[green]✓[/green] wrote {path} (auto-loaded from the current directory)")


@config_group.command("path")
@click.pass_context
def config_path(ctx: click.Context) -> None:
    """Print which config file is in use (if any)."""
    path = ctx.find_root().obj.get("config_path")
    if path is None and Path("livemodels.yaml").exists():
        path = Path("livemodels.yaml")
    click.echo(str(path) if path else "(none: defaults + environment)")
