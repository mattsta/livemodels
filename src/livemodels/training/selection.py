"""
Active-learning selection for training examples.

Prioritizes high-signal examples while removing near-duplicates and
promoting diversity in the final training batch.
"""

from __future__ import annotations

from dataclasses import dataclass

from livemodels.config import SelectionConfig
from livemodels.training.embedding import (
    SimilarityConfig,
    SimilarityScorer,
    create_similarity_scorer,
)
from livemodels.training.formatter import TrainingExample


@dataclass
class SelectionStats:
    """Summary statistics for selection."""

    total: int
    deduped: int
    selected: int
    dropped: int
    dedupe_removed: int
    signal_selected: int
    diversity_selected: int
    max_examples: int


@dataclass
class SelectionResult:
    """Selection output bundle."""

    selected: list[TrainingExample]
    dropped: list[TrainingExample]
    stats: SelectionStats


@dataclass
class _Candidate:
    example: TrainingExample
    text: str
    score: float
    index: int


class TrainingExampleSelector:
    """Selects high-signal, diverse training examples."""

    def __init__(
        self,
        similarity_scorer: SimilarityScorer,
        config: SelectionConfig,
    ):
        self.similarity_scorer = similarity_scorer
        self.config = config

    def select(self, examples: list[TrainingExample]) -> SelectionResult:
        """Select a subset of examples based on config."""
        if not examples:
            stats = SelectionStats(
                total=0,
                deduped=0,
                selected=0,
                dropped=0,
                dedupe_removed=0,
                signal_selected=0,
                diversity_selected=0,
                max_examples=0,
            )
            return SelectionResult(selected=[], dropped=[], stats=stats)

        candidates = self._build_candidates(examples)
        self._maybe_preload_texts([candidate.text for candidate in candidates])
        deduped = self._dedupe_candidates(candidates)

        max_examples = self.config.max_examples or len(deduped)
        max_examples = min(max_examples, len(deduped))

        if max_examples <= 0:
            selected_candidates = deduped
            signal_selected = len(selected_candidates)
            diversity_selected = 0
        else:
            diversity_count = int(max_examples * self.config.diversity_ratio)
            diversity_count = min(diversity_count, max_examples)
            signal_count = max_examples - diversity_count

            selected_candidates = deduped[:signal_count]
            remaining = deduped[signal_count:]

            diversity_selected_candidates = self._select_diverse(
                remaining,
                selected_candidates,
                diversity_count,
            )

            selected_candidates += diversity_selected_candidates
            signal_selected = signal_count
            diversity_selected = len(diversity_selected_candidates)

        selected = [candidate.example for candidate in selected_candidates]
        selected_ids = {(ex.conversation_id, ex.message_id) for ex in selected}
        dropped = [
            candidate.example
            for candidate in deduped
            if (candidate.example.conversation_id, candidate.example.message_id) not in selected_ids
        ]

        stats = SelectionStats(
            total=len(examples),
            deduped=len(deduped),
            selected=len(selected),
            dropped=len(dropped),
            dedupe_removed=len(candidates) - len(deduped),
            signal_selected=signal_selected,
            diversity_selected=diversity_selected,
            max_examples=max_examples,
        )

        return SelectionResult(selected=selected, dropped=dropped, stats=stats)

    def _maybe_preload_texts(self, texts: list[str]) -> None:
        preload = getattr(self.similarity_scorer, "preload_texts", None)
        if callable(preload):
            preload(texts)

    def _build_candidates(self, examples: list[TrainingExample]) -> list[_Candidate]:
        candidates: list[_Candidate] = []
        for idx, example in enumerate(examples):
            text = self._text_for(example)
            score = self._signal_score(example)
            candidates.append(
                _Candidate(
                    example=example,
                    text=text,
                    score=score,
                    index=idx,
                )
            )

        candidates.sort(key=lambda c: (-c.score, c.index))
        return candidates

    def _signal_score(self, example: TrainingExample) -> float:
        weights = self.config.signal_weights
        score = 0.0
        if example.metadata.get("has_correction"):
            score += weights.get("correction", 0.0)
        feedback = example.metadata.get("feedback")
        if feedback == "positive":
            score += weights.get("positive_feedback", 0.0)
        elif feedback == "negative":
            score += weights.get("negative_feedback", 0.0)
        if example.metadata.get("conversation_outcome") == "resolved":
            score += weights.get("resolved_outcome", 0.0)
        return score

    def _text_for(self, example: TrainingExample) -> str:
        if self.config.text_mode == "prompt_completion":
            return f"{example.prompt}\n{example.completion}"
        return str(example.prompt)

    def _dedupe_candidates(self, candidates: list[_Candidate]) -> list[_Candidate]:
        threshold = self.config.dedupe_similarity
        if threshold <= 0 or threshold >= 1:
            return list(candidates)

        kept: list[_Candidate] = []
        for candidate in candidates:
            if not kept:
                kept.append(candidate)
                continue

            is_duplicate = False
            for existing in kept:
                similarity = self.similarity_scorer.score(candidate.text, existing.text)
                if similarity >= threshold:
                    is_duplicate = True
                    break

            if not is_duplicate:
                kept.append(candidate)

        return kept

    def _select_diverse(
        self,
        candidates: list[_Candidate],
        seeds: list[_Candidate],
        count: int,
    ) -> list[_Candidate]:
        if count <= 0 or not candidates:
            return []

        pool = list(candidates)
        if self.config.diversity_pool_size > 0:
            pool = pool[: self.config.diversity_pool_size]

        selected: list[_Candidate] = []
        seed_texts = [candidate.text for candidate in seeds]

        while pool and len(selected) < count:
            best_idx = 0
            best_distance = -1.0
            for idx, candidate in enumerate(pool):
                if not seed_texts:
                    distance = 1.0
                else:
                    distances = [
                        1.0 - self.similarity_scorer.score(candidate.text, text)
                        for text in seed_texts
                    ]
                    distance = min(distances) if distances else 1.0

                if distance > best_distance:
                    best_distance = distance
                    best_idx = idx

            chosen = pool.pop(best_idx)
            selected.append(chosen)
            seed_texts.append(chosen.text)

        return selected


def build_example_selector(config: SelectionConfig) -> TrainingExampleSelector | None:
    """Build selector from config (returns None when disabled)."""
    if not config.enabled:
        return None

    similarity_config = SimilarityConfig(
        backend=config.backend,
        model_path=config.embedding_model,
        embedding_dim=config.embedding_dim,
        device=config.embedding_device,
    )
    scorer = create_similarity_scorer(similarity_config)
    return TrainingExampleSelector(similarity_scorer=scorer, config=config)
