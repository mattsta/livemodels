"""LoRA routing experiments: a :class:`VariantExperiment` in the ``lora`` namespace."""

from __future__ import annotations

import random

from livemodels.experiments.variant import StateStore, VariantExperiment

__all__ = ["LoRAExperiment", "StateStore"]


class LoRAExperiment(VariantExperiment):
    """Thompson-sampling experiment over named LoRA variants."""

    def __init__(
        self,
        experiment_id: str,
        variants: list[str],
        store: StateStore,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(
            namespace="lora",
            experiment_id=experiment_id,
            variants=variants,
            store=store,
            rng=rng or random.Random(),
        )
