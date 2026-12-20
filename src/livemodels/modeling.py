"""
Shared model/tokenizer loading.

Every component that loads a Hugging Face causal LM (inference engine, SFT/DPO
trainers, consolidation, evaluation) goes through this module so device
placement, precision, quantization and ``trust_remote_code`` are decided by one
set of rules instead of being re-implemented (inconsistently) in each caller.

Precision policy (``"auto"``):

==========  =====================  ==================================
device      inference dtype        training (weights / mixed precision)
==========  =====================  ==================================
cuda        bf16 if supported,     bf16 weights + bf16 AMP if supported,
            else fp16              else fp16 weights + fp16 AMP
mps         fp16                   fp32 weights, no AMP (MPS AMP is unreliable)
cpu         fp32                   fp32 weights, no AMP
==========  =====================  ==================================
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

from livemodels.torch_device import TorchDeviceKind, resolve_torch_device, transformers_device_map

log = logging.getLogger(__name__)

DTypeName = Literal["auto", "bfloat16", "float16", "float32"]
Quantization = Literal["none", "4bit", "8bit"]

VALID_DTYPES: frozenset[str] = frozenset({"auto", "bfloat16", "float16", "float32"})
VALID_QUANTIZATION: frozenset[str] = frozenset({"none", "4bit", "8bit"})


@dataclass(frozen=True)
class ModelLoadOptions:
    """How to load a model. Shared by inference, training, and evaluation."""

    device: str = "auto"
    dtype: str = "auto"
    quantization: str = "none"
    trust_remote_code: bool = False


@dataclass(frozen=True)
class TrainingPrecision:
    """Resolved precision for a training run."""

    device: TorchDeviceKind
    load_dtype: str  # torch dtype name used to load the frozen base weights
    bf16: bool  # Trainer mixed-precision flags
    fp16: bool

    def describe(self) -> str:
        amp = "bf16 AMP" if self.bf16 else "fp16 AMP" if self.fp16 else "no AMP"
        return f"{self.device}/{self.load_dtype} ({amp})"


def _torch() -> Any:
    import torch

    return torch


def _cuda_bf16_supported(torch: Any) -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    except Exception:
        return False


def resolve_inference_dtype(
    requested: str, device: TorchDeviceKind, *, torch: Any | None = None
) -> str:
    """Pick the dtype name for inference weights."""
    if requested != "auto":
        return requested
    torch = torch or _torch()
    if device == "cuda":
        return "bfloat16" if _cuda_bf16_supported(torch) else "float16"
    if device == "mps":
        return "float16"
    return "float32"


def resolve_training_precision(
    requested: str, device_request: str = "auto", *, torch: Any | None = None
) -> TrainingPrecision:
    """
    Pick load dtype and Trainer AMP flags for training.

    ``requested`` is ``auto``, ``bf16``, ``fp16`` or ``fp32``.
    """
    torch = torch or _torch()
    device = resolve_torch_device(device_request, torch=torch)
    if requested == "auto":
        if device == "cuda":
            requested = "bf16" if _cuda_bf16_supported(torch) else "fp16"
        else:
            requested = "fp32"
    if requested == "bf16":
        if device == "cuda" and not _cuda_bf16_supported(torch):
            raise ValueError("training.precision=bf16 but this GPU does not support bfloat16")
        # AMP flags only make sense on CUDA; elsewhere train directly in bf16 weights.
        return TrainingPrecision(device, "bfloat16", bf16=device == "cuda", fp16=False)
    if requested == "fp16":
        if device != "cuda":
            raise ValueError("training.precision=fp16 requires CUDA; use fp32 or bf16")
        return TrainingPrecision(device, "float16", bf16=False, fp16=True)
    if requested == "fp32":
        return TrainingPrecision(device, "float32", bf16=False, fp16=False)
    raise ValueError(f"Unknown training precision: {requested!r}")


def quantization_config(quantization: str, compute_dtype: str) -> Any | None:
    """Build a ``BitsAndBytesConfig`` (CUDA only), or None for unquantized loading."""
    if quantization in ("none", "", None):
        return None
    if quantization not in VALID_QUANTIZATION:
        raise ValueError(f"Unknown quantization: {quantization!r}")
    torch = _torch()
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"quantization={quantization} requires a CUDA GPU (bitsandbytes). "
            "Set training.quantization: none on CPU/MPS."
        )
    try:
        import bitsandbytes  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Quantized loading requires bitsandbytes: pip install 'livemodels[quant]'"
        ) from exc
    from transformers import BitsAndBytesConfig

    if quantization == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=getattr(torch, compute_dtype),
    )


_HF_LOGGING_UNIFIED = False


def unify_hf_logging() -> None:
    """Send transformers' logs through our handlers (one format; JSON-friendly)."""
    global _HF_LOGGING_UNIFIED
    if _HF_LOGGING_UNIFIED:
        return
    from transformers.utils import logging as hf_logging

    hf_logging.disable_default_handler()
    hf_logging.enable_propagation()
    hf_logging.disable_progress_bar()
    try:
        from datasets.utils.logging import disable_progress_bar

        disable_progress_bar()
    except ImportError:  # pragma: no cover - datasets is a core dependency
        pass
    _HF_LOGGING_UNIFIED = True


def load_tokenizer(model_path: str, *, trust_remote_code: bool = False) -> Any:
    """Load a tokenizer and make sure it has a pad token."""
    unify_hf_logging()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm(
    model_path: str,
    *,
    device: str = "auto",
    dtype: str = "float32",
    quantization: str = "none",
    trust_remote_code: bool = False,
) -> Any:
    """
    Load a causal LM with explicit dtype/device/quantization.

    ``dtype`` must already be resolved (not ``auto``); see
    :func:`resolve_inference_dtype` / :func:`resolve_training_precision`.
    """
    from transformers import AutoModelForCausalLM

    torch = _torch()
    if dtype == "auto":
        raise ValueError("load_causal_lm requires a resolved dtype, not 'auto'")
    kwargs: dict[str, Any] = {
        "dtype": getattr(torch, dtype),
        "trust_remote_code": trust_remote_code,
    }
    device_map = transformers_device_map(device, torch=torch)
    qconfig = quantization_config(quantization, compute_dtype=dtype)
    single_device = isinstance(device_map, dict) and set(device_map) == {""}
    if qconfig is not None or not single_device:
        # Quantized loads and multi-GPU sharding need accelerate dispatch.
        kwargs["device_map"] = device_map
    if qconfig is not None:
        kwargs["quantization_config"] = qconfig
    log.info(
        "loading model",
        extra={"model": model_path, "device": device, "dtype": dtype, "quantization": quantization},
    )
    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    if "device_map" not in kwargs and isinstance(device_map, dict):
        # Single device: load plainly and move, so Trainer/PEFT see an ordinary module
        # (no accelerate hooks, no "model is on multiple devices" handling).
        model = model.to(device_map[""])
    return model


def has_chat_template(tokenizer: Any) -> bool:
    return bool(getattr(tokenizer, "chat_template", None))


def quiet_trainer(trainer: Any) -> Any:
    """Remove transformers' stdout printer/progress callbacks (we report progress ourselves)."""
    from transformers.trainer_callback import PrinterCallback, ProgressCallback

    for callback in (PrinterCallback, ProgressCallback):
        trainer.remove_callback(callback)
    return trainer


def module_device(model: Any) -> str:
    """Device string for a model's parameters, in the form PEFT expects ("mps", "cpu", "cuda:0")."""
    device = next(model.parameters()).device
    if device.type == "cuda" and device.index is not None:
        return f"cuda:{device.index}"
    return str(device.type)
