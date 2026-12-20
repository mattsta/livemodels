"""
Unit tests for the FastAPI server layer.

These tests are intentionally light-weight: we inject a stub inference engine so
we can validate API behavior, persistence, and experiment state without loading
real models.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi.testclient import TestClient

from livemodels.config import Config, ModelConfig, StorageConfig, TrainingConfig
from livemodels.core.conversation import Conversation
from livemodels.inference.engine import GenerationConfig, GenerationResult, InferenceEngine
from livemodels.server.api import create_app
from livemodels.storage.conversations import ConversationRepository
from livemodels.storage.training_state import TrainingStateRepository


class _StubEngine(InferenceEngine):
    def __init__(self) -> None:
        self._current_lora: str | None = None
        self.last_config: GenerationConfig | None = None
        self.last_messages: list[dict[str, str]] | None = None

    async def generate(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        config = config or GenerationConfig()
        self.last_messages = messages
        self.last_config = config
        if config.lora_path is not None:
            self._current_lora = config.lora_path or None
        return GenerationResult(
            content="stub response",
            finish_reason="stop",
            tokens_used=10,
            latency_ms=0.0,
            metadata={"engine": "stub", "prompt_tokens": 7, "completion_tokens": 3},
        )

    async def generate_stream(
        self,
        messages: list[dict[str, str]],
        config: GenerationConfig | None = None,
    ):
        _ = messages
        _ = config
        yield "stub "
        yield "response"

    async def load_lora(self, lora_path: str) -> None:
        self._current_lora = lora_path

    async def unload_lora(self) -> None:
        self._current_lora = None

    @property
    def current_lora(self) -> str | None:
        return self._current_lora

    async def close(self) -> None:
        return None


class _UnlockedStubEngine(_StubEngine):
    def requires_serial_lock(self) -> bool:
        return False


def _make_config(tmp_path: Path) -> Config:
    db_path = tmp_path / "livemodels-test.db"
    storage = StorageConfig(
        db_url=f"sqlite+aiosqlite:///{db_path}",
        models_dir=tmp_path / "models",
        loras_dir=tmp_path / "loras",
        conversations_dir=tmp_path / "conversations",
    )
    model = ModelConfig(model_path="stub", engine="transformers", lora_path=None)
    training = TrainingConfig(auto_train=False, auto_enqueue=False)
    config = Config(model=model, storage=storage, training=training)
    config.ensure_directories()
    return config


def test_list_personas_and_loras(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    engine = _StubEngine()

    lora_a = tmp_path / "loras" / "a"
    lora_a.mkdir(parents=True)
    lora_file = tmp_path / "loras.yaml"
    lora_file.write_text(
        """
- name: a
  path: ./loras/a
  description: Variant A
""".strip()
        + "\n",
        encoding="utf-8",
    )

    app = create_app(config, engine=engine, lora_file=lora_file)
    with TestClient(app) as client:
        personas = client.get("/v1/personas").json()
        names = {p["name"] for p in personas["personalities"]}
        assert {"default", "concise", "thorough"}.issubset(names)

        loras = client.get("/v1/loras").json()
        assert any(item["name"] == "a" for item in loras["loras"])


def test_api_key_auth_rejects_missing_and_accepts_valid_key(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.api.api_keys = ["secret-key"]
    config.api.require_api_key = True
    engine = _StubEngine()

    app = create_app(config, engine=engine)
    with TestClient(app) as client:
        unauthorized = client.post(
            "/v1/chat/completions",
            json={"model": "livemodels", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert unauthorized.status_code == 401

        authorized = client.post(
            "/v1/chat/completions",
            headers={"X-API-Key": "secret-key"},
            json={"model": "livemodels", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert authorized.status_code == 200


def test_api_rate_limit_blocks_excess_requests(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    config.api.rate_limit_enabled = True
    config.api.rate_limit_requests_per_minute = 1
    engine = _StubEngine()

    app = create_app(config, engine=engine)
    with TestClient(app) as client:
        first = client.get("/v1/status")
        assert first.status_code == 200
        assert first.headers.get("X-RateLimit-Limit") == "1"
        assert first.headers.get("X-RateLimit-Remaining") == "0"

        second = client.get("/v1/status")
        assert second.status_code == 429


def test_worker_trigger_endpoint_persists_request(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    engine = _StubEngine()

    app = create_app(config, engine=engine)
    with TestClient(app) as client:
        trigger = client.post("/v1/worker/trigger", json={"force": True})
        assert trigger.status_code == 200
        payload = trigger.json()
        assert payload["status"] == "ok"
        assert payload["force"] is True

        status = client.get("/v1/worker/status")
        assert status.status_code == 200
        status_payload = status.json()
        assert status_payload["manual_trigger_pending"] is True
        assert status_payload["manual_trigger_force"] is True
        assert "queue" in status_payload


def test_chat_completion_sets_lora_and_persists_ids(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    engine = _StubEngine()

    lora_a = tmp_path / "loras" / "a"
    lora_a.mkdir(parents=True)
    lora_file = tmp_path / "loras.yaml"
    lora_file.write_text(
        """
- name: a
  path: ./loras/a
""".strip()
        + "\n",
        encoding="utf-8",
    )

    app = create_app(config, engine=engine, lora_file=lora_file)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "livemodels",
                "lora": "a",
                "messages": [{"role": "user", "content": "hi"}],
            },
        ).json()

        assert resp["choices"][0]["message"]["content"] == "stub response"
        assert resp["livemodels"]["conversation_id"]
        assert resp["livemodels"]["assistant_message_id"]
        assert resp["livemodels"]["lora"] == "a"
        assert engine.last_config is not None
        assert engine.last_config.lora_path == str(lora_a.resolve())

        conversation_id = resp["livemodels"]["conversation_id"]
        message_id = resp["livemodels"]["assistant_message_id"]

        feedback = client.post(
            f"/v1/conversations/{conversation_id}/messages/{message_id}/feedback",
            json={"feedback": "positive"},
        ).json()
        assert feedback["status"] == "ok"
        assert feedback["feedback"] == "positive"

    # Verify persistence in the database.
    repo = ConversationRepository(config.storage.db_url)
    asyncio.run(repo.initialize())
    try:
        conv = asyncio.run(repo.get(conversation_id))
        assert conv is not None
        assert conv.metadata.get("lora") == "a"
        saved_msg = next(m for m in conv.messages if m.id == message_id)
        assert saved_msg.feedback == "positive"
    finally:
        asyncio.run(repo.close())


def test_lora_experiment_updates_state_on_feedback(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    engine = _StubEngine()

    (tmp_path / "loras" / "a").mkdir(parents=True)
    (tmp_path / "loras" / "b").mkdir(parents=True)
    lora_file = tmp_path / "loras.yaml"
    lora_file.write_text(
        """
- name: a
  path: ./loras/a
- name: b
  path: ./loras/b
""".strip()
        + "\n",
        encoding="utf-8",
    )

    app = create_app(config, engine=engine, lora_file=lora_file)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "livemodels",
                "lora_experiment": "exp1",
                "lora_variants": ["a", "b"],
                "messages": [{"role": "user", "content": "hi"}],
            },
        ).json()

        conversation_id = resp["livemodels"]["conversation_id"]
        message_id = resp["livemodels"]["assistant_message_id"]
        chosen = resp["livemodels"]["lora"]
        assert chosen in {"a", "b"}

        client.post(
            f"/v1/conversations/{conversation_id}/messages/{message_id}/feedback",
            json={"feedback": "positive"},
        ).json()

    # Verify experiment state persisted and was updated for the chosen arm.
    state = TrainingStateRepository(config.storage.db_url)
    asyncio.run(state.initialize())
    try:
        saved = asyncio.run(state.get_state("lora_experiment:exp1"))
        assert isinstance(saved, dict)
        arms = (saved or {}).get("arms") or {}
        assert chosen in arms
        assert float(arms[chosen]["alpha"]) > 1.0
    finally:
        asyncio.run(state.close())


def test_experiment_admin_endpoints_list_get_and_reset(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    engine = _StubEngine()

    (tmp_path / "loras" / "a").mkdir(parents=True)
    (tmp_path / "loras" / "b").mkdir(parents=True)
    lora_file = tmp_path / "loras.yaml"
    lora_file.write_text(
        """
- name: a
  path: ./loras/a
- name: b
  path: ./loras/b
""".strip()
        + "\n",
        encoding="utf-8",
    )

    app = create_app(config, engine=engine, lora_file=lora_file)
    with TestClient(app) as client:
        chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "livemodels",
                "lora_experiment": "exp1",
                "lora_variants": ["a", "b"],
                "messages": [{"role": "user", "content": "hi"}],
            },
        ).json()
        conversation_id = chat["livemodels"]["conversation_id"]
        message_id = chat["livemodels"]["assistant_message_id"]

        client.post(
            f"/v1/conversations/{conversation_id}/messages/{message_id}/feedback",
            json={"feedback": "positive"},
        )

        listed = client.get("/v1/experiments/lora").json()
        experiment_ids = {item["experiment_id"] for item in listed["experiments"]}
        assert "exp1" in experiment_ids

        fetched = client.get("/v1/experiments/lora/exp1").json()
        assert fetched["namespace"] == "lora"
        assert fetched["experiment_id"] == "exp1"
        assert isinstance(fetched["state"], dict)

        namespace_report = client.get("/v1/experiments/lora/report").json()
        assert namespace_report["namespace"] == "lora"
        assert namespace_report["summary"]["experiments"] >= 1
        assert namespace_report["summary"]["total_observations"] >= 1

        single_report = client.get("/v1/experiments/lora/exp1/report").json()
        assert single_report["namespace"] == "lora"
        assert single_report["experiment_id"] == "exp1"
        assert single_report["algorithm"] == "thompson_beta_bernoulli"
        assert single_report["total_observations"] >= 1

        reset = client.post("/v1/experiments/lora/exp1/reset").json()
        assert reset["status"] == "ok"
        assert reset["deleted"] is True

        missing = client.get("/v1/experiments/lora/exp1")
        assert missing.status_code == 404


def test_policy_replay_endpoint_returns_scorecard(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    engine = _StubEngine()

    # Seed conversation with policy metadata + feedback for replay evaluation.
    repo = ConversationRepository(config.storage.db_url)
    asyncio.run(repo.initialize())
    try:
        conversation = Conversation(id="conv-replay", outcome="resolved")
        conversation.add_message("user", "hello")
        conversation.add_message(
            "assistant",
            "answer",
            metadata={"policy": {"policy_action": "speak", "policy_confidence": 0.91}},
            feedback="positive",
        )
        asyncio.run(repo.save(conversation))
    finally:
        asyncio.run(repo.close())

    app = create_app(config, engine=engine)
    with TestClient(app) as client:
        replay = client.get(
            "/v1/experiments/replay/policy",
            params={
                "candidate_min_confidence": 0.8,
                "candidate_allow_action": "speak",
            },
        )
        assert replay.status_code == 200
        payload = replay.json()
        assert payload["conversation_count"] >= 1
        assert payload["record_count"] >= 1
        assert payload["baseline"]["mean_reward"] is not None
        assert payload["candidate"]["selected_records"] >= 1


def test_streaming_chat_completion_emits_done_and_persists(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    engine = _StubEngine()

    app = create_app(config, engine=engine)
    with TestClient(app) as client:
        events: list[str] = []
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "livemodels",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        ) as resp:
            for line in resp.iter_lines():
                if line:
                    events.append(line)

        assert any(line.strip() == "data: [DONE]" for line in events)
        final_json = None
        for line in reversed(events):
            if line.startswith("data: ") and line.strip() != "data: [DONE]":
                payload = json.loads(line[len("data: ") :])
                if payload.get("livemodels"):
                    final_json = payload
                    break

        assert final_json is not None
        conversation_id = final_json["livemodels"]["conversation_id"]
        message_id = final_json["livemodels"]["assistant_message_id"]

    repo = ConversationRepository(config.storage.db_url)
    asyncio.run(repo.initialize())
    try:
        conv = asyncio.run(repo.get(conversation_id))
        assert conv is not None
        saved_msg = next(m for m in conv.messages if m.id == message_id)
        assert saved_msg.content == "stub response"
    finally:
        asyncio.run(repo.close())


def test_server_skips_engine_lock_when_engine_allows_concurrency(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    engine = _UnlockedStubEngine()

    class _FailingAsyncLock:
        async def __aenter__(self):
            raise AssertionError("engine_lock should not be acquired for this engine")

        async def __aexit__(self, exc_type, exc, tb):
            return False

    app = create_app(config, engine=engine)
    with TestClient(app) as client:
        client.app.state.engine_lock = _FailingAsyncLock()

        resp = client.post(
            "/v1/chat/completions",
            json={"model": "livemodels", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200

        events: list[str] = []
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "livemodels",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        ) as stream_resp:
            for line in stream_resp.iter_lines():
                if line:
                    events.append(line)

        assert any(line.strip() == "data: [DONE]" for line in events)


def test_persona_split_experiment_is_deterministic_and_records_feedback(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    engine = _StubEngine()

    app = create_app(config, engine=engine)
    with TestClient(app) as client:
        payload = {
            "model": "livemodels",
            "persona_experiment": "writing-style",
            "persona_experiment_strategy": "split",
            "persona_experiment_key": "user-123",
            "persona_variants": ["thorough", "concise"],
            "messages": [{"role": "user", "content": "hi"}],
        }
        resp1 = client.post("/v1/chat/completions", json=payload).json()
        resp2 = client.post("/v1/chat/completions", json=payload).json()

        chosen = resp1["livemodels"]["persona"]
        assert chosen in {"concise", "thorough"}
        assert resp2["livemodels"]["persona"] == chosen

        conversation_id = resp1["livemodels"]["conversation_id"]
        message_id = resp1["livemodels"]["assistant_message_id"]
        client.post(
            f"/v1/conversations/{conversation_id}/messages/{message_id}/feedback",
            json={"feedback": "positive"},
        )

    state = TrainingStateRepository(config.storage.db_url)
    asyncio.run(state.initialize())
    try:
        saved = asyncio.run(state.get_state("personality_experiment:writing-style"))
        assert isinstance(saved, dict)
        assert saved.get("algorithm") == "fixed_hash_split_v1"
        observations = (saved or {}).get("observations") or {}
        assert observations[chosen]["count"] >= 1
        assert float(observations[chosen]["reward_sum"]) >= 1.0
    finally:
        asyncio.run(state.close())


def test_lora_split_experiment_is_deterministic_and_records_feedback(tmp_path: Path) -> None:
    config = _make_config(tmp_path)
    engine = _StubEngine()

    (tmp_path / "loras" / "a").mkdir(parents=True)
    (tmp_path / "loras" / "b").mkdir(parents=True)
    lora_file = tmp_path / "loras.yaml"
    lora_file.write_text(
        """
- name: a
  path: ./loras/a
- name: b
  path: ./loras/b
""".strip()
        + "\n",
        encoding="utf-8",
    )

    app = create_app(config, engine=engine, lora_file=lora_file)
    with TestClient(app) as client:
        payload = {
            "model": "livemodels",
            "lora_experiment": "support-style",
            "lora_experiment_strategy": "split",
            "lora_experiment_key": "user-123",
            "lora_variants": ["b", "a"],
            "messages": [{"role": "user", "content": "hi"}],
        }
        resp1 = client.post("/v1/chat/completions", json=payload).json()
        resp2 = client.post("/v1/chat/completions", json=payload).json()

        chosen = resp1["livemodels"]["lora"]
        assert chosen in {"a", "b"}
        assert resp2["livemodels"]["lora"] == chosen

        conversation_id = resp1["livemodels"]["conversation_id"]
        message_id = resp1["livemodels"]["assistant_message_id"]
        client.post(
            f"/v1/conversations/{conversation_id}/messages/{message_id}/feedback",
            json={"feedback": "positive"},
        )

    state = TrainingStateRepository(config.storage.db_url)
    asyncio.run(state.initialize())
    try:
        saved = asyncio.run(state.get_state("lora_experiment:support-style"))
        assert isinstance(saved, dict)
        assert saved.get("algorithm") == "fixed_hash_split_v1"
        observations = (saved or {}).get("observations") or {}
        assert observations[chosen]["count"] >= 1
        assert float(observations[chosen]["reward_sum"]) >= 1.0
    finally:
        asyncio.run(state.close())
