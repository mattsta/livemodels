"""Health/readiness/metrics, admin auth, feedback validation, adapter admin, per-request metadata."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from livemodels.config import Config
from livemodels.inference.engine import GenerationConfig, GenerationResult, InferenceEngine
from livemodels.server.app import create_app


class Engine(InferenceEngine):
    def __init__(self) -> None:
        self._lora: str | None = None
        self.calls: list[GenerationConfig] = []

    async def generate(
        self, messages: list[dict[str, str]], config: GenerationConfig | None = None
    ) -> GenerationResult:
        config = config or GenerationConfig()
        self.calls.append(config)
        config.record("policy", {"policy_action": "speak", "request": len(self.calls)})
        return GenerationResult("ok", "stop", 3, 1.0, {"prompt_tokens": 2, "completion_tokens": 1})

    async def generate_stream(
        self, messages: list[dict[str, str]], config: GenerationConfig | None = None
    ) -> AsyncIterator[str]:
        yield "o"
        yield "k"

    async def load_lora(self, lora_path: str) -> None:
        self._lora = lora_path

    async def unload_lora(self) -> None:
        self._lora = None

    @property
    def current_lora(self) -> str | None:
        return self._lora

    async def close(self) -> None:
        return None


def _config(tmp_path: Path, **api: Any) -> Config:
    return Config(storage={"data_dir": str(tmp_path)}, api={"adapter_watch_seconds": 0, **api})


def _chat(client: TestClient, **extra: Any) -> dict[str, Any]:
    body = {"messages": [{"role": "user", "content": "hi"}], **extra}
    response = client.post("/v1/chat/completions", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_health_ready_metrics_models(tmp_path: Path) -> None:
    with TestClient(create_app(_config(tmp_path), engine=Engine())) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        ready = client.get("/readyz")
        assert ready.status_code == 200 and ready.json()["ready"] is True
        _chat(client)
        metrics = client.get("/metrics").text
        assert "livemodels_model_loaded 1.0" in metrics
        ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
        assert "livemodels" in ids


def test_policy_metadata_is_per_request(tmp_path: Path) -> None:
    with TestClient(create_app(_config(tmp_path), engine=Engine())) as client:
        first = _chat(client)["livemodels"]
        second = _chat(client)["livemodels"]
        conv1 = client.get(f"/v1/conversations/{first['conversation_id']}").json()
        conv2 = client.get(f"/v1/conversations/{second['conversation_id']}").json()
        assert conv1["id"] != conv2["id"]
        assert first["assistant_message_id"] != second["assistant_message_id"]


def test_feedback_validation(tmp_path: Path) -> None:
    with TestClient(create_app(_config(tmp_path), engine=Engine())) as client:
        meta = _chat(client)["livemodels"]
        conv = client.get(f"/v1/conversations/{meta['conversation_id']}").json()
        user_id = next(m["id"] for m in conv["messages"] if m["role"] == "user")
        base = f"/v1/conversations/{meta['conversation_id']}/messages"
        assert (
            client.post(f"{base}/{meta['assistant_message_id']}/feedback", json={}).status_code
            == 400
        )
        assert (
            client.post(f"{base}/{user_id}/feedback", json={"feedback": "positive"}).status_code
            == 400
        )
        assert (
            client.post(
                f"{base}/{meta['assistant_message_id']}/feedback", json={"feedback": "meh"}
            ).status_code
            == 422
        )
        ok = client.post(
            f"{base}/{meta['assistant_message_id']}/feedback", json={"correction": "better"}
        )
        assert ok.status_code == 200 and ok.json()["feedback"] == "negative"


def test_admin_endpoints_need_admin_key(tmp_path: Path) -> None:
    config = _config(tmp_path, api_keys=["client"], admin_api_keys=["admin"], require_api_key=True)
    with TestClient(create_app(config, engine=Engine())) as client:
        client_hdr = {"Authorization": "Bearer client"}
        admin_hdr = {"X-API-Key": "admin"}
        assert client.get("/v1/status").status_code == 401
        assert client.get("/v1/status", headers=client_hdr).status_code == 200
        assert client.post("/v1/worker/trigger", json={}, headers=client_hdr).status_code == 401
        assert client.post("/v1/worker/trigger", json={}, headers=admin_hdr).status_code == 200
        assert client.get("/v1/admin/adapters", headers=client_hdr).status_code == 401
        assert client.get("/v1/admin/adapters", headers=admin_hdr).status_code == 200
        assert client.get("/healthz").status_code == 200  # ops endpoints stay open


def test_adapter_promotion_respects_evaluation(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"")
    (adapter / "livemodels_eval.json").write_text(json.dumps({"passed": False}))
    engine = Engine()
    with TestClient(create_app(_config(tmp_path), engine=engine)) as client:
        denied = client.post("/v1/admin/adapters/promote", json={"path": str(adapter)})
        assert denied.status_code == 409
        forced = client.post(
            "/v1/admin/adapters/promote", json={"path": str(adapter), "force": True}
        )
        assert forced.status_code == 200
        assert engine.current_lora == str(adapter)
        rolled = client.post("/v1/admin/adapters/rollback").json()
        assert rolled["active"] is None and engine.current_lora is None


def test_streaming_includes_ids_and_done(tmp_path: Path) -> None:
    with TestClient(create_app(_config(tmp_path), engine=Engine())) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={"stream": True, "messages": [{"role": "user", "content": "hi"}]},
        ) as response:
            lines = [line for line in response.iter_lines() if line.startswith("data: ")]
        assert lines[-1] == "data: [DONE]"
        final = json.loads(lines[-2][6:])
        assert final["choices"][0]["finish_reason"] == "stop"
        assert final["livemodels"]["assistant_message_id"]
