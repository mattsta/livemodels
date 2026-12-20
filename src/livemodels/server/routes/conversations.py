"""Conversation retrieval and asynchronous feedback."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from livemodels.experiments.feedback import record_experiment_feedback
from livemodels.server.context import ServerContext, get_ctx
from livemodels.server.schemas import FeedbackRequest

router = APIRouter(tags=["feedback"])


@router.get("/v1/conversations/{conversation_id}")
async def get_conversation(
    conversation_id: str, ctx: ServerContext = Depends(get_ctx)
) -> dict[str, Any]:
    conversation = await ctx.storage.get(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {
        "id": conversation.id,
        "created_at": conversation.created_at.isoformat(),
        "outcome": conversation.outcome,
        "metadata": conversation.metadata,
        "messages": [
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "feedback": m.feedback,
                "correction": m.correction,
                "timestamp": m.timestamp.isoformat(),
            }
            for m in conversation.messages
        ],
    }


@router.post("/v1/conversations/{conversation_id}/messages/{message_id}/feedback")
async def submit_feedback(
    conversation_id: str,
    message_id: str,
    body: FeedbackRequest,
    ctx: ServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """
    Rate (``positive``/``negative``) and/or correct an assistant reply.

    A correction implies negative feedback and becomes the training target for
    that turn. Re-sending the same feedback is idempotent; changing it replaces
    the earlier rating in any running experiment.
    """
    if body.feedback is None and body.correction is None:
        raise HTTPException(status_code=400, detail="Provide 'feedback' and/or 'correction'")
    conversation = await ctx.storage.get(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    target = next((m for m in conversation.messages if m.id == message_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail="Message not found")
    if target.role != "assistant":
        raise HTTPException(status_code=400, detail="Feedback applies to assistant messages only")

    if body.feedback is not None:
        target.feedback = body.feedback
    if body.correction is not None:
        correction = body.correction.strip()
        if not correction:
            raise HTTPException(status_code=400, detail="correction must be non-empty")
        target.correction = correction
        target.feedback = "negative"

    if ctx.training_stack is not None:
        await ctx.training_stack.handler.on_message_updated(conversation, target)
    else:
        await ctx.storage.save(conversation)
    updated = await record_experiment_feedback(conversation, target, ctx.state_store)
    return {
        "status": "ok",
        "conversation_id": conversation_id,
        "message_id": message_id,
        "feedback": target.feedback,
        "has_correction": target.correction is not None,
        "experiments_updated": updated,
    }
