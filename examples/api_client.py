#!/usr/bin/env python3
"""
Talk to a running LiveModels server and send feedback.

    livemodels serve                     # in another terminal
    pip install openai httpx             # client-side dependencies
    python examples/api_client.py

Set LIVEMODELS_URL / LIVEMODELS_API_KEY if your server isn't local or needs a key.
"""

from __future__ import annotations

import os

import httpx
from openai import OpenAI

BASE = os.environ.get("LIVEMODELS_URL", "http://127.0.0.1:8000")
KEY = os.environ.get("LIVEMODELS_API_KEY", "unused-locally")


def main() -> None:
    client = OpenAI(base_url=f"{BASE}/v1", api_key=KEY)
    http = httpx.Client(base_url=BASE, headers={"Authorization": f"Bearer {KEY}"}, timeout=120)

    # 1. Chat (OpenAI-compatible). LiveModels adds ids for feedback in `livemodels`.
    reply = client.chat.completions.create(
        model="livemodels",
        messages=[{"role": "user", "content": "What's the capital of Australia?"}],
        max_tokens=64,
    )
    meta = reply.model_extra["livemodels"]
    print("assistant:", reply.choices[0].message.content)

    # 2. Continue the same conversation (send history; only the new user turn is added).
    follow_up = client.chat.completions.create(
        model="livemodels",
        messages=[
            {"role": "user", "content": "What's the capital of Australia?"},
            {"role": "assistant", "content": reply.choices[0].message.content or ""},
            {"role": "user", "content": "And its population?"},
        ],
        extra_body={"conversation_id": meta["conversation_id"]},
    )
    print("assistant:", follow_up.choices[0].message.content)

    # 3. Feedback: a correction becomes the training target for that reply.
    feedback_url = f"/v1/conversations/{meta['conversation_id']}/messages/{meta['assistant_message_id']}/feedback"
    print(
        http.post(feedback_url, json={"correction": "The capital of Australia is Canberra."}).json()
    )

    # 4. Streaming
    print("streaming: ", end="")
    for chunk in client.chat.completions.create(
        model="livemodels",
        messages=[{"role": "user", "content": "Count to five."}],
        stream=True,
    ):
        print(chunk.choices[0].delta.content or "", end="", flush=True)
    print()

    # 5. What does the server know?
    print(http.get("/v1/status").json())
    print(http.get(f"/v1/conversations/{meta['conversation_id']}").json()["messages"][-1])


if __name__ == "__main__":
    main()
