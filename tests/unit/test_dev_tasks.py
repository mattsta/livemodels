"""The repo-hygiene rules used by `scripts/dev.py hygiene` (and CI)."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("dev_tasks", ROOT / "scripts" / "dev.py")
assert spec and spec.loader
dev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dev)


def test_rejects_state_weights_and_planning_docs() -> None:
    problems = dev.hygiene_problems(
        [
            "livemodels.db",
            "loras/a/adapter_model.safetensors",
            ".attic/docs/PLAN.md",
            "livemodels-data/x.json",
            "docs/PROJECT_PLAN.md",
            "docs/BRAINSTORM_AUDIT.md",
        ]
    )
    assert len(problems) >= 6


def test_accepts_user_facing_docs_and_code() -> None:
    files = [
        "README.md",
        "STATUS.md",
        "CHANGELOG.md",
        "docs/ARCHITECTURE.md",
        "src/livemodels/config.py",
    ]
    assert dev.hygiene_problems(files) == []
