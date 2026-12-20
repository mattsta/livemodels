"""Persona experiments: a :class:`VariantExperiment` in the ``personality`` namespace."""

from __future__ import annotations

import random

from livemodels.experiments.variant import StateStore, VariantExperiment

__all__ = ["PersonalityExperiment", "StateStore"]


class PersonalityExperiment(VariantExperiment):
    """Thompson-sampling experiment over named personas."""

    def __init__(
        self,
        experiment_id: str,
        variants: list[str],
        store: StateStore,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(
            namespace="personality",
            experiment_id=experiment_id,
            variants=variants,
            store=store,
            rng=rng or random.Random(),
        )
