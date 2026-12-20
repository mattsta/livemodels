"""``livemodels doctor``: diagnose the environment, config, storage and model access."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import anyio
import click
from rich.table import Table

from livemodels.cli.common import console, print_json, run_async
from livemodels.config import Config

Status = Literal["ok", "warn", "fail", "info"]

# Tested ranges; keep in sync with pyproject.toml.
SUPPORTED = {
    "torch": ("2.16", None),
    "transformers": ("5.27", "6"),
    "peft": ("0.22", None),
    "trl": ("1.20", "2"),
    "accelerate": ("1.16", None),
    "datasets": ("5.2", None),
}


@dataclass
class Check:
    area: str
    name: str
    status: Status
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {"area": self.area, "name": self.name, "status": self.status, "detail": self.detail}


def _version_tuple(v: str) -> tuple[int, ...]:
    out = []
    for part in v.split("+")[0].split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def check_packages() -> list[Check]:
    checks: list[Check] = []
    py_ok = sys.version_info >= (3, 11)
    checks.append(Check("python", "version", "ok" if py_ok else "fail", platform.python_version()))
    for name, (lo, hi) in SUPPORTED.items():
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            checks.append(Check("packages", name, "fail", "not installed"))
            continue
        vt = _version_tuple(version)
        ok = vt >= _version_tuple(lo) and (hi is None or vt < _version_tuple(hi))
        rng = f">={lo}" + (f",<{hi}" if hi else "")
        checks.append(Check("packages", name, "ok" if ok else "warn", f"{version} (tested {rng})"))
    return checks


def check_device(config: Config) -> list[Check]:
    from livemodels.modeling import resolve_inference_dtype, resolve_training_precision
    from livemodels.torch_device import resolve_torch_device

    checks: list[Check] = []
    try:
        import torch
    except ImportError:
        return [Check("device", "torch", "fail", "torch not importable")]

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        mem = props.total_memory / 2**30
        bf16 = torch.cuda.is_bf16_supported()
        checks.append(
            Check(
                "device",
                "cuda",
                "ok",
                f"{torch.cuda.device_count()}x {props.name} ({mem:.0f} GiB, bf16={'yes' if bf16 else 'no'})",
            )
        )
    else:
        checks.append(Check("device", "cuda", "info", "not available"))
    from livemodels.torch_device import _torch_mps_available

    mps = getattr(torch.backends, "mps", None)
    reported = bool(mps and mps.is_available())
    if _torch_mps_available(torch):
        checks.append(Check("device", "mps", "ok", "available"))
    elif reported:
        checks.append(
            Check(
                "device",
                "mps",
                "warn",
                f"present but torch {torch.__version__} kernels fail on this macOS; using CPU "
                "(upgrade macOS or pin an older torch)",
            )
        )
    else:
        checks.append(Check("device", "mps", "info", "not available"))

    try:
        device = resolve_torch_device(config.model.device)
        dtype = resolve_inference_dtype(config.model.dtype, device)
        checks.append(
            Check(
                "device",
                "inference",
                "ok",
                f"model.device={config.model.device} -> {device}/{dtype}",
            )
        )
        if device == "cpu":
            checks.append(
                Check(
                    "device",
                    "performance",
                    "warn",
                    "running on CPU: training and generation will be slow",
                )
            )
    except ValueError as exc:
        checks.append(Check("device", "inference", "fail", str(exc)))
    try:
        precision = resolve_training_precision(config.training.precision, config.model.device)
        checks.append(Check("device", "training", "ok", precision.describe()))
    except ValueError as exc:
        checks.append(Check("device", "training", "fail", str(exc)))
    return checks


def check_optional(config: Config) -> list[Check]:
    checks: list[Check] = []

    def has(module: str) -> bool:
        try:
            __import__(module)
            return True
        except Exception:
            return False

    if config.training.quantization != "none":
        ok = has("bitsandbytes")
        checks.append(
            Check(
                "extras",
                "bitsandbytes",
                "ok" if ok else "fail",
                "installed" if ok else "training.quantization set; pip install 'livemodels[quant]'",
            )
        )
    if config.model.engine == "vllm":
        ok = has("vllm") and platform.system() == "Linux"
        checks.append(
            Check(
                "extras",
                "vllm",
                "ok" if ok else "fail",
                "installed"
                if ok
                else "model.engine=vllm needs Linux+CUDA and `uv pip install vllm`",
            )
        )
    backends = {
        config.selection.backend,
        config.training.preference_similarity_backend,
    }
    if "sentence_transformers" in backends:
        ok = has("sentence_transformers")
        checks.append(
            Check(
                "extras",
                "sentence-transformers",
                "ok" if ok else "fail",
                "installed" if ok else "pip install 'livemodels[embeddings]'",
            )
        )
    return checks


def check_config(config: Config, config_path: Path | None) -> list[Check]:
    checks = [
        Check(
            "config",
            "source",
            "info",
            str(config_path) if config_path else "defaults + environment",
        ),
        Check("config", "model", "info", f"{config.model.model_path} via {config.model.engine}"),
    ]
    for feature in config.experimental_features():
        checks.append(
            Check("config", "experimental", "warn", f"{feature} enabled (see docs/EXPERIMENTAL.md)")
        )
    if config.model.trust_remote_code:
        checks.append(
            Check("security", "trust_remote_code", "warn", "model repos may execute arbitrary code")
        )
    if not config.api.require_api_key:
        checks.append(
            Check(
                "security",
                "api auth",
                "info",
                "API keys disabled: only bind `serve` to localhost, or set api.require_api_key",
            )
        )
    if (
        config.extensions.inference_engine
        or config.extensions.policy_engine
        or config.extensions.quality_filters
    ):
        checks.append(
            Check("security", "extensions", "info", "plugins configured: config is trusted code")
        )
    if not config.filter.enable_safety_filter:
        checks.append(
            Check("config", "safety filter", "warn", "disabled: PII may enter training data")
        )
    return checks


async def check_storage(config: Config) -> list[Check]:
    from livemodels.storage.database import SCHEMA_VERSION, sqlite_path
    from livemodels.storage.training_state import SCHEMA_VERSION_KEY, TrainingStateRepository
    from livemodels.training.adapters import AdapterRegistry

    checks: list[Check] = []
    data_dir = config.storage.data_dir
    if data_dir.exists():
        writable = os.access(data_dir, os.W_OK)
        checks.append(
            Check(
                "storage",
                "data_dir",
                "ok" if writable else "fail",
                f"{data_dir.resolve()}" + ("" if writable else " (not writable)"),
            )
        )
    else:
        checks.append(
            Check("storage", "data_dir", "warn", f"{data_dir} missing; run `livemodels init`")
        )
        return checks

    db_file = sqlite_path(config.storage.db_url)
    if db_file is not None and not db_file.exists():
        checks.append(
            Check("storage", "database", "warn", f"{db_file} missing; run `livemodels init`")
        )
        return checks

    state = TrainingStateRepository(config.storage.db_url)
    try:
        await state.initialize()
        version = (await state.get_state(SCHEMA_VERSION_KEY) or {}).get("version")
        if version is None:
            checks.append(
                Check("storage", "schema", "warn", "version not recorded; run `livemodels init`")
            )
        elif int(version) < SCHEMA_VERSION:
            checks.append(
                Check(
                    "storage",
                    "schema",
                    "warn",
                    f"v{version} < v{SCHEMA_VERSION}; run `livemodels init`",
                )
            )
        else:
            checks.append(Check("storage", "schema", "ok", f"v{version}"))
        active = await AdapterRegistry(state).get_active()
        if active is None:
            checks.append(Check("adapters", "active", "info", "none (serving base model)"))
        elif not await anyio.Path(active.path).exists():
            checks.append(
                Check(
                    "adapters", "active", "fail", f"{active.version_id}: path missing {active.path}"
                )
            )
        else:
            from livemodels.inference.lora_manager import adapter_base_model

            base = adapter_base_model(Path(active.path))
            mismatch = base and base != config.model.model_path
            checks.append(
                Check(
                    "adapters",
                    "active",
                    "warn" if mismatch else "ok",
                    f"{active.version_id}"
                    + (
                        f" (trained on {base}, config uses {config.model.model_path})"
                        if mismatch
                        else ""
                    ),
                )
            )
    except Exception as exc:
        checks.append(Check("storage", "database", "fail", f"{type(exc).__name__}: {exc}"))
    finally:
        await state.close()
    return checks


def check_model(config: Config) -> list[Check]:
    path = config.model.model_path
    if Path(path).expanduser().exists():
        return [Check("model", "weights", "ok", f"local path {path}")]
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(path, "config.json")
        if isinstance(cached, str):
            return [Check("model", "weights", "ok", f"{path} in Hugging Face cache")]
    except Exception:  # noqa: S110 - best effort
        pass
    offline = os.environ.get("HF_HUB_OFFLINE") == "1"
    return [
        Check(
            "model",
            "weights",
            "fail" if offline else "info",
            f"{path} not cached; will download on first use"
            + (" (but HF_HUB_OFFLINE=1)" if offline else ""),
        )
    ]


def run_checks(config: Config, config_path: Path | None) -> list[Check]:
    checks = check_packages()
    checks += check_device(config)
    checks += check_optional(config)
    checks += check_config(config, config_path)
    checks += run_async(check_storage(config))
    checks += check_model(config)
    return checks


@click.command()
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output.")
@click.pass_context
def doctor(ctx: click.Context, as_json: bool) -> None:
    """Check Python/packages, devices, config, storage and model availability."""
    obj: dict[str, Any] = ctx.find_root().ensure_object(dict)
    checks = run_checks(obj["config"], obj.get("config_path"))
    failed = any(c.status == "fail" for c in checks)
    if as_json:
        print_json({"ok": not failed, "checks": [c.to_dict() for c in checks]})
    else:
        icons = {
            "ok": "[green]✓[/green]",
            "warn": "[yellow]![/yellow]",
            "fail": "[red]✗[/red]",
            "info": "[dim]·[/dim]",
        }
        table = Table(show_header=True, header_style="bold", title="livemodels doctor")
        table.add_column("")
        table.add_column("Area")
        table.add_column("Check")
        table.add_column("Detail")
        for c in checks:
            table.add_row(icons[c.status], c.area, c.name, c.detail)
        console.print(table)
        console.print(
            "[red]Problems found.[/red]" if failed else "[green]No blocking problems.[/green]"
        )
    if failed:
        sys.exit(1)
