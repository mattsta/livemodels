"""Inference engines (Transformers, vLLM) with LoRA adapter support. Exports are lazy."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from livemodels.inference.engine import GenerationConfig, GenerationResult, InferenceEngine
    from livemodels.inference.factory import create_engine
    from livemodels.inference.lora_manager import LoRAManager, LoRAVersion
    from livemodels.inference.transformers_engine import TransformersEngine
    from livemodels.inference.vllm_engine import VLLMEngine

_EXPORTS = {
    "GenerationConfig": "engine",
    "GenerationResult": "engine",
    "InferenceEngine": "engine",
    "create_engine": "factory",
    "LoRAManager": "lora_manager",
    "LoRAVersion": "lora_manager",
    "TransformersEngine": "transformers_engine",
    "VLLMEngine": "vllm_engine",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'livemodels.inference' has no attribute {name!r}")
    return getattr(importlib.import_module(f"livemodels.inference.{module}"), name)
