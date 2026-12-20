#!/usr/bin/env python3
"""
Developer and release automation for LiveModels (pure Python, no shell scripts).

    uv run python scripts/dev.py <task> [<task> ...]
    uv run python scripts/dev.py --list

Tasks:
    install        uv sync + install pre-commit hooks
    lint           ruff check + ruff format --check
    format         ruff --fix + ruff format
    typecheck      mypy (strict) over src/
    test           unit + integration tests (no model downloads)
    cov            tests with a coverage report
    e2e            real-model end-to-end tests (SmolLM2-135M; downloads ~270 MB once)
    docs-config    regenerate docs/CONFIGURATION.md from the config models
    docs-check     fail if docs/CONFIGURATION.md is stale
    hygiene        fail if databases, weights, runtime state, planning docs, large
                   files or machine-specific paths are tracked/staged in git
    build          build sdist + wheel into dist/
    wheel-smoke    install the built wheel into a fresh venv and run the CLI
    check          lint + typecheck + docs-check + hygiene + test (what CI runs)
    release-check  check + e2e + build + wheel-smoke (the release gate)
    clean          remove caches and build output

Every task exits non-zero on failure; multi-task runs stop at the first failure
and print a summary table.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UV = shutil.which("uv") or "uv"

Task = Callable[[], None]
TASKS: dict[str, tuple[Task, str]] = {}


class TaskFailed(RuntimeError):
    pass


def task(name: str, help_text: str) -> Callable[[Task], Task]:
    def register(fn: Task) -> Task:
        TASKS[name] = (fn, help_text)
        return fn

    return register


def run(*cmd: str, env: dict[str, str] | None = None, cwd: Path = ROOT) -> None:
    """Run a command (argument list, never a shell string); raise on failure."""
    print(f"$ {' '.join(cmd)}", flush=True)
    merged = {**os.environ, **(env or {})}
    result = subprocess.run(list(cmd), cwd=cwd, env=merged, check=False)
    if result.returncode != 0:
        raise TaskFailed(f"{cmd[0]} exited with {result.returncode}")


def uv_run(*cmd: str, env: dict[str, str] | None = None) -> None:
    run(UV, "run", *cmd, env=env)


# ------------------------------------------------------------------- quality


@task("install", "uv sync + pre-commit hooks")
def install() -> None:
    run(UV, "sync")
    uv_run("pre-commit", "install")


@task("lint", "ruff check + format check")
def lint() -> None:
    uv_run("ruff", "check", ".")
    uv_run("ruff", "format", "--check", ".")


@task("format", "auto-fix lint and format")
def fmt() -> None:
    uv_run("ruff", "check", "--fix", ".")
    uv_run("ruff", "format", ".")


@task("typecheck", "mypy --strict over src/")
def typecheck() -> None:
    uv_run("mypy")


@task("test", "unit + integration tests")
def test() -> None:
    uv_run("pytest", "-n", "auto", "-q")


@task("cov", "tests with coverage")
def cov() -> None:
    uv_run(
        "pytest", "-n", "auto", "-q", "--cov=livemodels", "--cov-report=term-missing:skip-covered"
    )


@task("e2e", "real-model end-to-end tests")
def e2e() -> None:
    uv_run("pytest", "-m", "model", "-q", env={"LIVEMODELS_E2E_ALLOW_DOWNLOAD": "1"})


# ---------------------------------------------------------------------- docs


def _config_docs() -> str:
    sys.path.insert(0, str(ROOT / "scripts"))
    from gen_config_docs import render  # type: ignore[import-not-found]

    return str(render())


@task("docs-config", "regenerate docs/CONFIGURATION.md")
def docs_config() -> None:
    (ROOT / "docs" / "CONFIGURATION.md").write_text(_config_docs())
    print("wrote docs/CONFIGURATION.md")


@task("docs-check", "fail if docs/CONFIGURATION.md is stale")
def docs_check() -> None:
    if (ROOT / "docs" / "CONFIGURATION.md").read_text() != _config_docs():
        raise TaskFailed("docs/CONFIGURATION.md is stale; run `scripts/dev.py docs-config`")
    print("docs/CONFIGURATION.md is current")


# ------------------------------------------------------------------- hygiene

FORBIDDEN_SUFFIXES = {
    ".db",
    ".sqlite",
    ".sqlite3",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".gguf",
    ".onnx",
}
FORBIDDEN_DIRS = {"livemodels-data", ".attic", "models", "loras", "checkpoints", "dist", "build"}
FORBIDDEN_NAMES = {
    ".env",
    "settings.local.json",
    "livemodels_eval.json",
    "livemodels_holdout.jsonl",
    "training_lineage.json",
}
PLANNING_WORDS = re.compile(
    r"plan|roadmap|brainstorm|audit|remediation|progress|todo|notes|vision|story|tutorial",
    re.IGNORECASE,
)
ABSOLUTE_PATH = re.compile(r"/Users/[a-z]|/home/[a-z]+/")
MAX_BYTES = 1024 * 1024
SIZE_EXEMPT = {"uv.lock"}


def tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached"], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout
    return [line for line in out.splitlines() if line]


def hygiene_problems(files: Sequence[str]) -> list[str]:
    problems: list[str] = []
    for name in files:
        path = Path(name)
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or path.name in FORBIDDEN_NAMES:
            problems.append(f"generated/state/private file: {name}")
        if FORBIDDEN_DIRS.intersection(path.parts[:-1]):
            problems.append(f"file inside a runtime/archive directory: {name}")
        if path.suffix.lower() in {".md", ".txt"} and PLANNING_WORDS.search(path.stem):
            problems.append(f"planning/intermediate document: {name}")
        full = ROOT / name
        if not full.is_file():
            continue
        if name not in SIZE_EXEMPT and full.stat().st_size > MAX_BYTES:
            problems.append(f"file larger than 1 MiB: {name}")
        if name == "scripts/dev.py":
            continue
        try:
            text = full.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            if ABSOLUTE_PATH.search(line):
                problems.append(f"machine-specific path at {name}:{lineno}")
                break
    return problems


@task("hygiene", "check tracked/staged files for things that must not be committed")
def hygiene() -> None:
    files = tracked_files()
    problems = hygiene_problems(files)
    for problem in problems:
        print(f"  ✗ {problem}")
    if problems:
        raise TaskFailed(f"{len(problems)} hygiene problem(s)")
    print(f"hygiene ok ({len(files)} tracked files)")


# --------------------------------------------------------------------- build


@task("build", "build sdist + wheel")
def build() -> None:
    shutil.rmtree(ROOT / "dist", ignore_errors=True)
    run(UV, "build")


@task("wheel-smoke", "install the wheel in a fresh venv and run the CLI")
def wheel_smoke() -> None:
    wheels = sorted((ROOT / "dist").glob("livemodels-*.whl"))
    if not wheels:
        raise TaskFailed("no wheel in dist/; run the build task first")
    with tempfile.TemporaryDirectory(prefix="livemodels-wheel-") as tmp:
        venv = Path(tmp) / "venv"
        run(UV, "venv", "-q", str(venv))
        env = {"VIRTUAL_ENV": str(venv)}
        run(UV, "pip", "install", "-q", str(wheels[-1]), env=env)
        exe = venv / "bin" / "livemodels"
        data_env = {"LIVEMODELS_STORAGE__DATA_DIR": str(Path(tmp) / "data")}
        run(str(exe), "--version", env=data_env)
        run(str(exe), "init", env=data_env)
        run(str(exe), "config", "show", "-s", "model", env=data_env)


# ------------------------------------------------------------------- composite


@task("check", "lint + typecheck + docs-check + hygiene + test")
def check() -> None:
    for name in ("lint", "typecheck", "docs-check", "hygiene", "test"):
        TASKS[name][0]()


@task("release-check", "check + e2e + build + wheel-smoke")
def release_check() -> None:
    for name in ("check", "e2e", "build", "wheel-smoke"):
        TASKS[name][0]()


@task("clean", "remove caches and build output")
def clean() -> None:
    for name in ("dist", "build", ".pytest_cache", ".mypy_cache", ".ruff_cache", "htmlcov"):
        shutil.rmtree(ROOT / name, ignore_errors=True)
    (ROOT / ".coverage").unlink(missing_ok=True)
    for cache in ROOT.rglob("__pycache__"):
        if ".venv" not in cache.parts:
            shutil.rmtree(cache, ignore_errors=True)


# ---------------------------------------------------------------------- main


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("tasks", nargs="*", help="task names (see --list)")
    parser.add_argument("--list", action="store_true", help="list tasks")
    parser.add_argument("--report", type=Path, help="write a JSON summary of task results")
    args = parser.parse_args(argv)

    if args.list or not args.tasks:
        for name, (_, help_text) in TASKS.items():
            print(f"  {name:14} {help_text}")
        return 0
    unknown = [t for t in args.tasks if t not in TASKS]
    if unknown:
        parser.error(f"unknown task(s): {', '.join(unknown)}")

    results: list[dict[str, object]] = []
    exit_code = 0
    for name in args.tasks:
        start = time.monotonic()
        print(f"\n=== {name} ===", flush=True)
        try:
            TASKS[name][0]()
            status = "pass"
        except TaskFailed as exc:
            status, exit_code = f"fail: {exc}", 1
        results.append(
            {"task": name, "status": status, "seconds": round(time.monotonic() - start, 1)}
        )
        if exit_code:
            break

    print("\n=== summary ===")
    for r in results:
        print(f"  {r['task']:14} {r['status']:40} {r['seconds']}s")
    if args.report:
        args.report.write_text(json.dumps({"results": results, "ok": exit_code == 0}, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
