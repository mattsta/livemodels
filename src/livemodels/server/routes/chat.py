"""OpenAI-compatible chat completions."""

from __future__ import annotations

import contextlib
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from livemodels.core.conversation import Conversation, Message
from livemodels.inference.engine import GenerationConfig, GenerationResult
from livemodels.server.context import ServerContext, get_ctx
from livemodels.server.loras import persist_lora_metadata, select_lora
from livemodels.server.personas import (
    coerce_stop_sequences,
    ensure_conversation_system_prompt,
    persist_persona_metadata,
    select_persona,
)
from livemodels.server.schemas import ChatCompletionRequest, ChatCompletionResponse

router = APIRouter(tags=["openai"])


async def _load_conversation(
    ctx: ServerContext, request: ChatCompletionRequest
) -> tuple[Conversation, list[Message]]:
    """Load/create the conversation; returns it plus the newly added user messages."""
    incoming = [{"role": m.role, "content": m.content} for m in request.messages]
    added: list[Message] = []
    conversation = (
        await ctx.storage.get(request.conversation_id) if request.conversation_id else None
    )
    if conversation is None:
        conversation = (
            Conversation(id=request.conversation_id) if request.conversation_id else Conversation()
        )
        for msg in incoming:
            m = conversation.add_message(msg["role"], msg["content"])  # type: ignore[arg-type]
            if m.role == "user":
                added.append(m)
        return conversation, added
    # Existing conversation: clients usually resend full history; append only the newest user turn.
    last_user = next((m for m in reversed(incoming) if m["role"] == "user"), None)
    if last_user and (
        not conversation.messages
        or conversation.messages[-1].role != "user"
        or conversation.messages[-1].content != last_user["content"]
    ):
        added.append(conversation.add_message("user", last_user["content"]))
    return conversation, added


def _generation_config(
    ctx: ServerContext, request: ChatCompletionRequest, persona_gen: Any, lora_path: str | None
) -> GenerationConfig:
    cfg = ctx.config.model
    stops: list[str] = []
    for stop in [*(persona_gen.stop_sequences or []), *coerce_stop_sequences(request.stop)]:
        if stop and stop not in stops:
            stops.append(stop)

    def pick(request_value: Any, persona_value: Any, default: Any) -> Any:
        if persona_value is not None:
            return persona_value
        return request_value if request_value is not None else default

    return GenerationConfig(
        max_tokens=pick(request.max_tokens, persona_gen.max_tokens, cfg.max_tokens),
        temperature=pick(request.temperature, persona_gen.temperature, cfg.temperature),
        top_p=pick(request.top_p, persona_gen.top_p, cfg.top_p),
        top_k=pick(request.top_k, persona_gen.top_k, None),
        stop_sequences=stops,
        stream=request.stream,
        lora_path=lora_path,
        metadata_sink={},
    )


@router.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completion(
    request: ChatCompletionRequest, ctx: ServerContext = Depends(get_ctx)
) -> Any:
    """
    OpenAI-compatible chat completion (``stream=true`` for SSE).

    Works with the OpenAI SDK::

        client = OpenAI(base_url="http://localhost:8000/v1", api_key="...")
        client.chat.completions.create(model="livemodels", messages=[...])

    The response's ``livemodels`` block carries ``conversation_id`` and
    ``assistant_message_id`` for the feedback endpoint.
    """
    if request.lora is None and request.model.startswith("lora:"):
        request.lora = request.model.removeprefix("lora:")

    conversation, new_user_messages = await _load_conversation(ctx, request)
    store = ctx.state_store
    try:
        persona = await select_persona(
            conversation=conversation,
            registry=ctx.persona_registry,
            persona=request.persona,
            persona_experiment=request.persona_experiment,
            persona_variants=request.persona_variants,
            persona_experiment_strategy=request.persona_experiment_strategy,
            persona_experiment_key=request.persona_experiment_key,
            state_store=store,
        )
        lora = await select_lora(
            conversation=conversation,
            registry=ctx.lora_registry,
            lora=request.lora,
            lora_experiment=request.lora_experiment,
            lora_variants=request.lora_variants,
            lora_experiment_strategy=request.lora_experiment_strategy,
            lora_experiment_key=request.lora_experiment_key,
            state_store=store,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc).strip("'\"")) from exc

    persist_persona_metadata(conversation, selection=persona)
    persist_lora_metadata(conversation, selection=lora)
    injected_system = ensure_conversation_system_prompt(
        conversation, personality=persona.personality, apply_mode=request.persona_apply_mode
    )
    lora_path = str(lora.variant.path) if lora.variant else None
    gen_config = _generation_config(ctx, request, persona.personality.generation, lora_path)
    messages = conversation.to_messages_list()

    stack = ctx.training_stack
    if stack is not None:
        for user_msg in new_user_messages:
            await stack.handler.on_message_added(conversation, user_msg)
    elif new_user_messages:
        # Persist the user turn now so a failed or abandoned generation doesn't lose it.
        await ctx.storage.save(conversation)

    async def finalize(content: str, metadata: dict[str, Any]) -> Message:
        assistant = conversation.add_message("assistant", content)
        sink = gen_config.metadata_sink or {}
        for key in ("policy", "multistream"):
            value = metadata.get(key, sink.get(key))
            if value:
                assistant.metadata[key] = value
        if metadata.get("synthetic") or sink.get("synthetic"):
            assistant.metadata["synthetic"] = True
        if stack is not None:
            await stack.handler.on_message_added(conversation, assistant)
        else:
            await ctx.storage.save(conversation)
        return assistant

    extension = {
        "conversation_id": conversation.id,
        "persona": persona.personality.name,
        "persona_experiment": persona.experiment_id,
        "persona_variants": persona.variants,
        "persona_experiment_strategy": persona.experiment_strategy,
        "injected_system_prompt": injected_system,
        "lora": lora.variant.name if lora.variant else None,
        "lora_path": lora_path,
        "lora_experiment": lora.experiment_id,
        "lora_variants": lora.variants,
        "lora_experiment_strategy": lora.experiment_strategy,
        "current_engine_lora": ctx.engine.current_lora,
    }
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    if request.stream:
        return StreamingResponse(
            _stream(
                ctx, request, messages, gen_config, finalize, extension, completion_id, created
            ),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    lock = ctx.engine_lock if ctx.engine.requires_serial_lock() else contextlib.nullcontext()
    async with lock:
        result: GenerationResult = await ctx.engine.generate(messages, gen_config)
    assistant = await finalize(result.content, result.metadata)

    prompt_tokens = result.metadata.get("prompt_tokens")
    completion_tokens = result.metadata.get("completion_tokens")
    if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int):
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
    else:
        usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": int(result.tokens_used),
        }

    return ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=request.model,
        choices=[
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.content},
                "finish_reason": result.finish_reason,
            }
        ],
        usage=usage,
        livemodels={
            **extension,
            "assistant_message_id": assistant.id,
            "engine": result.metadata.get("engine"),
            "latency_ms": round(result.latency_ms, 1),
        },
    )


async def _stream(
    ctx: ServerContext,
    request: ChatCompletionRequest,
    messages: list[dict[str, str]],
    gen_config: GenerationConfig,
    finalize: Any,
    extension: dict[str, Any],
    completion_id: str,
    created: int,
) -> AsyncIterator[str]:
    def chunk(
        delta: dict[str, Any], finish: str | None = None, extra: dict[str, Any] | None = None
    ) -> str:
        payload: dict[str, Any] = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": request.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        if extra:
            payload["livemodels"] = extra
        return f"data: {json.dumps(payload)}\n\n"

    yield chunk({"role": "assistant"})
    text = ""
    lock = ctx.engine_lock if ctx.engine.requires_serial_lock() else contextlib.nullcontext()
    try:
        async with lock:
            async for piece in ctx.engine.generate_stream(messages, gen_config):
                text += piece
                yield chunk({"content": piece})
    except Exception as exc:  # report the error in-band; the HTTP status is already sent
        yield f"data: {json.dumps({'error': {'message': str(exc), 'type': type(exc).__name__}})}\n\n"
        yield "data: [DONE]\n\n"
        return
    assistant = await finalize(text, {})
    finish = str((gen_config.metadata_sink or {}).get("finish_reason") or "stop")
    yield chunk({}, finish, {**extension, "assistant_message_id": assistant.id})
    yield "data: [DONE]\n\n"
