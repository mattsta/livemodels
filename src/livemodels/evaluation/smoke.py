"""Generation smoke checks: does the model still produce non-empty, non-echo text?"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any


@dataclass(frozen=True)
class SmokeThresholds:
    max_new_tokens: int = 64
    min_chars: int = 5
    max_empty_ratio: float = 0.5
    max_echo_ratio: float = 0.7


@dataclass
class SmokeResult:
    prompts_used: int
    empty_ratio: float
    echo_ratio: float
    mean_response_chars: float
    passed: bool
    samples: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompts_used": self.prompts_used,
            "empty_ratio": self.empty_ratio,
            "echo_ratio": self.echo_ratio,
            "mean_response_chars": self.mean_response_chars,
            "passed": self.passed,
            "samples": self.samples,
        }


def run_smoke_checks(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    thresholds: SmokeThresholds | None = None,
    *,
    prompts_are_templated: bool = True,
) -> SmokeResult:
    """
    Greedy-generate for each prompt and flag empty or prompt-echoing responses.

    ``prompts_are_templated`` means the prompt text already contains the chat
    template's special tokens (so the tokenizer must not add BOS again).
    """
    import torch

    t = thresholds or SmokeThresholds()
    if not prompts:
        return SmokeResult(0, 0.0, 0.0, 0.0, True)

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    empty = echo = total_chars = 0
    samples: list[dict[str, str]] = []
    try:
        for prompt in prompts:
            inputs = tokenizer(
                prompt, return_tensors="pt", add_special_tokens=not prompts_are_templated
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=t.max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            new_tokens = out[0][inputs["input_ids"].shape[1] :]
            response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            total_chars += len(response)
            if len(response) < t.min_chars:
                empty += 1
            elif SequenceMatcher(None, prompt.strip()[-500:], response).ratio() >= t.max_echo_ratio:
                echo += 1
            samples.append({"prompt": prompt[-200:], "response": response[:200]})
    finally:
        if was_training:
            model.train()

    n = len(prompts)
    empty_ratio, echo_ratio = empty / n, echo / n
    return SmokeResult(
        prompts_used=n,
        empty_ratio=empty_ratio,
        echo_ratio=echo_ratio,
        mean_response_chars=total_chars / n,
        passed=empty_ratio <= t.max_empty_ratio and echo_ratio <= t.max_echo_ratio,
        samples=samples,
    )
