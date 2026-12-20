"""
Centralized torch device policy.

LiveModels intentionally keeps *all* device selection logic in one place so we
don't scatter ad-hoc checks like `torch.cuda.is_available()` around the codebase.

Goals:
- Single entry point for `cuda -> mps -> cpu` fallback ("auto" mode)
- Stable, testable helpers for:
  - selecting the effective device kind
  - producing a `transformers`-compatible `device_map`
  - freeing accelerator caches on shutdown
"""

from __future__ import annotations

import contextlib
from typing import Any, Literal

TorchDeviceKind = Literal["cuda", "mps", "cpu"]
TorchDeviceRequest = Literal["auto", "cuda", "mps", "cpu"]


def _torch_cuda_available(torch: Any) -> bool:
    cuda = getattr(torch, "cuda", None)
    is_available = getattr(cuda, "is_available", None)
    if not callable(is_available):
        return False
    try:
        return bool(is_available())
    except Exception:
        return False


def _torch_mps_available(torch: Any) -> bool:
    backends = getattr(torch, "backends", None)
    mps = getattr(backends, "mps", None)
    is_available = getattr(mps, "is_available", None)
    is_built = getattr(mps, "is_built", None)
    if not callable(is_available):
        return False
    try:
        available = bool(is_available())
    except Exception:
        return False
    if callable(is_built):
        try:
            return available and bool(is_built())
        except Exception:
            return available
    return available


def resolve_torch_device(
    requested: str = "auto",
    *,
    torch: Any | None = None,
) -> TorchDeviceKind:
    """
    Resolve a torch device kind.

    Args:
        requested: "auto", "cuda", "mps", or "cpu"
        torch: Optional injected torch module (for testing)

    Returns:
        "cuda", "mps", or "cpu"

    Raises:
        ValueError: If requested is unknown or unavailable.
    """
    requested_norm = (requested or "auto").strip().lower()
    if torch is None:
        import torch as torch_module

        torch = torch_module

    if requested_norm not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError(f"Unsupported device request: {requested}")

    if requested_norm == "cpu":
        return "cpu"

    cuda_ok = _torch_cuda_available(torch)
    mps_ok = _torch_mps_available(torch)

    if requested_norm == "cuda":
        if not cuda_ok:
            raise ValueError("Requested device 'cuda' but CUDA is not available")
        return "cuda"

    if requested_norm == "mps":
        if not mps_ok:
            raise ValueError("Requested device 'mps' but MPS is not available")
        return "mps"

    # auto: cuda -> mps -> cpu
    if cuda_ok:
        return "cuda"
    if mps_ok:
        return "mps"
    return "cpu"


def transformers_device_map(
    requested: str = "auto",
    *,
    torch: Any | None = None,
) -> str | dict[str, str]:
    """
    Build a `transformers`-compatible `device_map` from a device request.

    Notes:
    - When CUDA exists and requested is "auto", we return `"auto"` to allow
      Accelerate to shard/offload when needed.
    - For MPS/CPU we return a single-device map to keep behavior explicit and
      cross-platform.
    """
    if torch is None:
        import torch as torch_module

        torch = torch_module

    requested_norm = (requested or "auto").strip().lower()

    if requested_norm == "auto" and _torch_cuda_available(torch):
        return "auto"

    resolved = resolve_torch_device(requested_norm, torch=torch)
    if resolved == "cuda":
        return {"": "cuda:0"}
    if resolved == "mps":
        return {"": "mps"}
    return {"": "cpu"}


def empty_torch_cache(*, torch: Any | None = None) -> None:
    """
    Best-effort accelerator cache clearing.

    Intended for shutdown/cleanup paths (trainers, engines, consolidation).
    """
    if torch is None:
        import torch as torch_module

        torch = torch_module

    if _torch_cuda_available(torch):
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()

    if _torch_mps_available(torch):
        mps = getattr(torch, "mps", None)
        empty_cache = getattr(mps, "empty_cache", None)
        if callable(empty_cache):
            with contextlib.suppress(Exception):
                empty_cache()
