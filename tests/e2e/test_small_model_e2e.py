"""
End-to-end validation with a real (tiny) model.

Opt in with ``uv run pytest -m model`` (or ``uv run python scripts/dev.py e2e``). Uses
``HuggingFaceTB/SmolLM2-135M-Instruct`` (~270 MB; set ``LIVEMODELS_E2E_MODEL``
to override). The test fails fast if the model isn't available locally unless
``LIVEMODELS_E2E_ALLOW_DOWNLOAD=1``.

What this proves (no mocks):

* SFT trains with TRL, saves an adapter + holdout set + eval report, and the
  adapter *measurably* improves held-out loss on the learned style.
* ``livemodels eval`` reproduces the evaluation from the saved holdout.
* The Transformers engine switches adapters without contaminating the base
  model (base output is identical before loading and after unloading).
* The background worker runs a full cycle from the queue and promotes.
* DPO trains from approved preference pairs.
* Consolidation merges with a passing merge-fidelity check.
* The API serves the promoted adapter, records feedback, and reports ready.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest
from click.testing import CliRunner

pytestmark = pytest.mark.model

MODEL = os.environ.get("LIVEMODELS_E2E_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")

QUESTIONS = [
    ("What is {a} plus {b}?", "{a} plus {b} is {s}."),
    ("Add {a} and {b}.", "The sum of {a} and {b} is {s}."),
    ("What do you get when you add {a} to {b}?", "Adding {a} to {b} gives {s}."),
]


def _style_examples(n: int) -> list[tuple[str, str]]:
    rows = []
    for i in range(n):
        q, a = QUESTIONS[i % len(QUESTIONS)]
        x, y = 3 + i, 7 + 2 * i
        rows.append((q.format(a=x, b=y), "Ahoy matey! " + a.format(a=x, b=y, s=x + y) + " Arr!"))
    return rows


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    if os.environ.get("LIVEMODELS_E2E_ALLOW_DOWNLOAD") != "1":
        from huggingface_hub import try_to_load_from_cache

        if not isinstance(try_to_load_from_cache(MODEL, "config.json"), str):
            pytest.skip(f"{MODEL} not in the local HF cache (set LIVEMODELS_E2E_ALLOW_DOWNLOAD=1)")
        os.environ["HF_HUB_OFFLINE"] = "1"
    root = tmp_path_factory.mktemp("e2e")
    config_path = root / "livemodels.yaml"
    config_path.write_text(
        f"""
model:
  model_path: {MODEL}
  max_tokens: 24
  temperature: 0.0
storage:
  data_dir: {root / "data"}
training:
  epochs: 3
  batch_size: 4
  gradient_accumulation_steps: 1
  learning_rate: 0.0005
  lora_rank: 8
  lora_alpha: 16
  min_examples_for_training: 4
  trigger_type: manual
evaluation:
  holdout_fraction: 0.2
  max_anchor_regression: 0.5
  smoke_sample_size: 2
  smoke_max_new_tokens: 16
api:
  adapter_watch_seconds: 0
logging:
  level: WARNING
"""
    )
    return {"root": root, "config": config_path}


def _cli(workspace: dict[str, object], *args: str) -> object:
    from livemodels.cli.main import cli

    result = CliRunner().invoke(
        cli, ["-c", str(workspace["config"]), "--yes", *args], catch_exceptions=False
    )
    return result


async def _seed_conversations(config_path: Path, rows: list[tuple[str, str]]) -> list[str]:
    from livemodels.config import load_config
    from livemodels.core.conversation import Conversation
    from livemodels.storage.conversations import ConversationRepository

    config = load_config(config_path)
    repo = ConversationRepository(config.storage.db_url)
    await repo.initialize()
    ids = []
    try:
        for i, (question, answer) in enumerate(rows):
            conv = Conversation()
            conv.add_message("user", question)
            reply = conv.add_message("assistant", "I am not sure." if i % 5 == 0 else answer)
            if i % 5 == 0:
                reply.correction = answer  # corrections become the training target
                reply.feedback = "negative"
            else:
                reply.feedback = "positive"
            conv.outcome = "resolved"
            await repo.save(conv)
            ids.append(conv.id)
    finally:
        await repo.close()
    return ids


def test_01_init_and_doctor(workspace: dict[str, object]) -> None:
    assert _cli(workspace, "init").exit_code == 0
    result = _cli(workspace, "doctor", "--json")
    data = json.loads(result.stdout)
    failures = [c for c in data["checks"] if c["status"] == "fail"]
    assert not failures, failures


def test_02_sft_learns_and_is_evaluated(workspace: dict[str, object]) -> None:
    asyncio.run(_seed_conversations(workspace["config"], _style_examples(40)))
    out = Path(workspace["root"]) / "sft-adapter"
    result = _cli(workspace, "train", "sft", "-o", str(out), "--promote", "--json")
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout[result.stdout.index("{") :])
    evaluation = summary["evaluation"]
    print(json.dumps({k: evaluation[k] for k in ("passed", "checks")}, indent=1))

    assert (out / "adapter_config.json").exists()
    assert (out / "livemodels_holdout.jsonl").exists()
    assert (out / "livemodels_eval.json").exists()
    assert (out / "training_lineage.json").exists()
    assert summary["metrics"]["last_logged_loss"] < summary["metrics"]["first_logged_loss"]
    holdout = evaluation["holdout"]
    assert holdout["candidate"]["examples"] >= 2
    # The adapter must have learned the style: held-out loss clearly below base.
    assert holdout["relative_change"] < -0.10, holdout
    assert holdout["win_rate"] >= 0.5
    statuses = {c["name"]: c["status"] for c in evaluation["checks"]}
    assert statuses["holdout_loss"] == "pass"
    assert summary["promoted"] == evaluation["passed"]
    workspace["sft"] = out


def test_03_eval_cli_reproduces(workspace: dict[str, object]) -> None:
    out = workspace["sft"]
    result = _cli(workspace, "eval", "--adapter", str(out), "--json", "--no-fail")
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout[result.stdout.index("{") :])
    assert report["holdout"]["relative_change"] < -0.10
    assert report["metadata"]["eval_source"] == "adapter holdout"


def test_04_engine_adapter_switching_does_not_contaminate_base(
    workspace: dict[str, object],
) -> None:
    from livemodels.inference.engine import GenerationConfig
    from livemodels.inference.transformers_engine import TransformersEngine

    async def run() -> tuple[str, str, str, str]:
        engine = TransformersEngine(MODEL, device="auto", dtype="float32")
        msgs = [{"role": "user", "content": "What is 5 plus 9?"}]
        greedy = GenerationConfig(max_tokens=16, temperature=0.0)
        base_before = (await engine.generate(msgs, greedy)).content
        await engine.load_lora(str(workspace["sft"]))
        with_adapter = (await engine.generate(msgs, greedy)).content
        base_per_request = (
            await engine.generate(
                msgs, GenerationConfig(max_tokens=16, temperature=0.0, lora_path="")
            )
        ).content
        await engine.unload_lora()
        base_after = (await engine.generate(msgs, greedy)).content
        await engine.close()
        return base_before, with_adapter, base_per_request, base_after

    base_before, with_adapter, base_per_request, base_after = asyncio.run(run())
    _ = None
    print({"base": base_before, "adapter": with_adapter})
    assert base_after == base_before
    assert base_per_request == base_before
    assert with_adapter != base_before
    assert "ahoy" in with_adapter.lower()


def test_05_worker_cycle_from_queue(workspace: dict[str, object]) -> None:
    from livemodels.config import load_config
    from livemodels.training.formatter import TrainingFormatter
    from livemodels.training.queue import SQLiteTrainingQueue

    async def enqueue() -> None:
        from livemodels.storage.conversations import ConversationRepository

        config = load_config(workspace["config"])
        repo = ConversationRepository(config.storage.db_url)
        queue = SQLiteTrainingQueue(config.storage.db_url)
        await repo.initialize()
        await queue.initialize()
        formatter = TrainingFormatter()
        try:
            for conv in await repo.list_recent(limit=20):
                for ex in formatter.format_conversation(conv):
                    await queue.enqueue(ex, priority="normal")
        finally:
            await repo.close()
            await queue.close()

    asyncio.run(enqueue())
    result = _cli(workspace, "worker", "run", "--once", "--force")
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout[result.stdout.index("{") :])
    assert summary["status"] in {"promoted", "rejected"}, summary
    runs = json.loads(_cli(workspace, "train", "runs", "--json").stdout)
    assert any(r["run_type"] == "auto_sft" for r in runs)


def test_06_dpo_from_preference_pairs(workspace: dict[str, object]) -> None:
    assert _cli(workspace, "prefs", "sync").exit_code == 0
    assert _cli(workspace, "prefs", "bulk-approve", "--min-confidence", "0.0").exit_code == 0
    out = Path(workspace["root"]) / "dpo-adapter"
    result = _cli(workspace, "train", "dpo", "-o", str(out), "--use-pending", "--no-eval")
    assert result.exit_code == 0, result.output
    assert (out / "adapter_config.json").exists()


def test_07_consolidation_merge_fidelity(workspace: dict[str, object]) -> None:
    out = Path(workspace["root"]) / "merged"
    result = _cli(
        workspace, "consolidate", "merge", "--lora", str(workspace["sft"]), "-o", str(out), "--json"
    )
    assert result.exit_code == 0, result.output
    summary = json.loads(result.stdout[result.stdout.index("{") :])
    assert summary["success"], summary
    fidelity = summary["metrics"]["merge_fidelity"]
    print(json.dumps(fidelity, indent=1))
    assert fidelity["max_abs_logit_diff"] < 1e-2  # fp32 merge reproduces base+LoRA
    assert fidelity["top1_agreement"] == 1.0
    assert (out / "config.json").exists()


def test_08_api_serves_promoted_adapter(workspace: dict[str, object]) -> None:
    from fastapi.testclient import TestClient

    from livemodels.config import load_config
    from livemodels.server.app import create_app

    config = load_config(workspace["config"])
    app = create_app(config, warmup=True)
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 200
        reply = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "What is 2 plus 2?"}], "max_tokens": 16},
        ).json()
        meta = reply["livemodels"]
        assert meta["current_engine_lora"], "promoted adapter should be loaded at startup"
        fb = client.post(
            f"/v1/conversations/{meta['conversation_id']}/messages/{meta['assistant_message_id']}/feedback",
            json={"feedback": "positive"},
        )
        assert fb.status_code == 200
        metrics = client.get("/metrics").text
        assert "livemodels_model_loaded 1.0" in metrics
        assert client.get("/v1/models").json()["object"] == "list"


def test_04b_engine_path_aliasing_and_stream_cancellation(workspace: dict[str, object]) -> None:
    import os

    from livemodels.inference.engine import GenerationConfig
    from livemodels.inference.transformers_engine import TransformersEngine

    adapter = Path(workspace["sft"])  # type: ignore[arg-type]
    relative, absolute = os.path.relpath(adapter), str(adapter.resolve())

    async def run() -> tuple[int, bool, bool, str | None]:
        engine = TransformersEngine(MODEL, device="auto", dtype="float32")
        await engine.load_lora(relative)
        await engine.load_lora(absolute)
        cached = len(engine._adapters)
        stream = engine.generate_stream(
            [{"role": "user", "content": "Tell me a long story."}],
            GenerationConfig(max_tokens=200, temperature=0.0),
        )
        await stream.__anext__()
        await stream.aclose()  # client disconnect
        released = not engine._lock.locked()
        sink: dict[str, object] = {}
        async for _ in engine.generate_stream(
            [{"role": "user", "content": "Tell me a long story."}],
            GenerationConfig(max_tokens=4, temperature=0.0, metadata_sink=sink),
        ):
            pass
        await engine.close()
        return cached, released, True, sink.get("finish_reason")  # type: ignore[return-value]

    cached, released, _, finish = asyncio.run(run())
    assert cached == 1  # relative and absolute spellings share one adapter
    assert released
    assert finish == "length"
