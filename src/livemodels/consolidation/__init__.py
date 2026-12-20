"""Consolidation: merge adapters into base models. Exports are lazy."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from livemodels.consolidation.detector import SaturationConfig, SaturationDetector
    from livemodels.consolidation.pipeline import ConsolidationPipeline, ConsolidationResult

_EXPORTS = {
    "SaturationConfig": "detector",
    "SaturationDetector": "detector",
    "ConsolidationPipeline": "pipeline",
    "ConsolidationResult": "pipeline",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'livemodels.consolidation' has no attribute {name!r}")
    return getattr(importlib.import_module(f"livemodels.consolidation.{module}"), name)
