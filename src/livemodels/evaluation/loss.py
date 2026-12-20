"""Per-example completion loss (negative log-likelihood) under a causal LM."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from livemodels.training.rendering import tokenize_for_loss


@dataclass(frozen=True)
class ExampleLoss:
    """Summed NLL (nats) over the completion tokens of one example."""

    nll_sum: float
    n_tokens: int

    @property
    def mean_nll(self) -> float:
        return self.nll_sum / self.n_tokens if self.n_tokens else float("nan")


@dataclass(frozen=True)
class LossSummary:
    """Token-weighted aggregate over a set of examples."""

    examples: int
    tokens: int
    mean_nll: float  # nats/token, token-weighted
    perplexity: float

    @classmethod
    def from_losses(cls, losses: Sequence[ExampleLoss]) -> LossSummary:
        tokens = sum(loss.n_tokens for loss in losses)
        nll = sum(loss.nll_sum for loss in losses)
        mean = nll / tokens if tokens else float("nan")
        ppl = math.exp(mean) if tokens and mean < 50 else float("inf") if tokens else float("nan")
        return cls(examples=len(losses), tokens=tokens, mean_nll=mean, perplexity=ppl)

    def to_dict(self) -> dict[str, Any]:
        return {
            "examples": self.examples,
            "tokens": self.tokens,
            "mean_nll": self.mean_nll,
            "perplexity": self.perplexity,
        }


def compute_losses(
    model: Any,
    tokenizer: Any,
    records: Sequence[dict[str, Any]],
    *,
    batch_size: int = 4,
    max_length: int = 1024,
) -> list[ExampleLoss]:
    """
    Compute completion-only NLL for each record (same masking as training).

    Records are TRL prompt-completion dicts from :mod:`livemodels.training.rendering`.
    Returned list is in the same order as ``records``.
    """
    import torch

    tokenized = [tokenize_for_loss(r, tokenizer, max_length=max_length) for r in records]
    order = sorted(range(len(tokenized)), key=lambda i: len(tokenized[i][0]))
    results: list[ExampleLoss | None] = [None] * len(tokenized)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    device = next(model.parameters()).device

    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(order), max(1, batch_size)):
            batch_idx = order[start : start + batch_size]
            width = max(len(tokenized[i][0]) for i in batch_idx)
            ids = torch.full((len(batch_idx), width), pad_id, dtype=torch.long)
            attn = torch.zeros((len(batch_idx), width), dtype=torch.long)
            labels = torch.full((len(batch_idx), width), -100, dtype=torch.long)
            for row, i in enumerate(batch_idx):
                seq, mask = tokenized[i]
                n = len(seq)
                ids[row, :n] = torch.tensor(seq)
                attn[row, :n] = 1
                labels[row, :n] = torch.tensor(
                    [t if m else -100 for t, m in zip(seq, mask, strict=True)]
                )
            ids, attn, labels = ids.to(device), attn.to(device), labels.to(device)
            with torch.no_grad():
                logits = model(input_ids=ids, attention_mask=attn).logits.float()
            shift_logits = logits[:, :-1, :]
            shift_labels = labels[:, 1:]
            token_nll = torch.nn.functional.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(shift_labels.shape)
            valid = shift_labels != -100
            sums = (token_nll * valid).sum(dim=1).tolist()
            counts = valid.sum(dim=1).tolist()
            for row, i in enumerate(batch_idx):
                results[i] = ExampleLoss(nll_sum=float(sums[row]), n_tokens=int(counts[row]))
    finally:
        if was_training:
            model.train()
    return [r for r in results if r is not None]
