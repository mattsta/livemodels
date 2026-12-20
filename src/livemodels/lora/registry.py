"""
LoRA registry (variant name -> adapter path).

The registry exists so experiments and routing can refer to stable, human
readable names rather than raw filesystem paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from livemodels.lora.models import LoRAVariant


def _parse_variant(raw: Any, *, base_dir: Path) -> LoRAVariant | None:
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or "").strip()
    if not name:
        return None
    path_raw = raw.get("path")
    if not path_raw:
        return None
    path = Path(str(path_raw))
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    description = str(raw.get("description") or "")
    return LoRAVariant(name=name, path=path, description=description)


@dataclass
class LoRARegistry:
    """In-memory registry of LoRA variants."""

    variants: dict[str, LoRAVariant]

    @classmethod
    def empty(cls) -> LoRARegistry:
        return cls(variants={})

    @classmethod
    def from_yaml(cls, path: Path) -> LoRARegistry:
        """
        Load LoRA variants from YAML.

        Supported formats:
        1) list at root:
           - name: baseline
             path: ./loras/baseline
        2) dict with key 'loras' or 'variants':
           loras:
             - name: ...
        """
        import yaml

        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            if "loras" in payload:
                payload = payload.get("loras")
            elif "variants" in payload:
                payload = payload.get("variants")

        if not isinstance(payload, list):
            raise ValueError("LoRA YAML must be a list or {loras: [...]} / {variants: [...]}")

        base_dir = path.parent.resolve()
        variants: dict[str, LoRAVariant] = {}
        for item in payload:
            variant = _parse_variant(item, base_dir=base_dir)
            if variant:
                variants[variant.name] = variant
        return cls(variants=variants)

    def merged(self, other: LoRARegistry) -> LoRARegistry:
        merged = dict(self.variants)
        merged.update(other.variants)
        return LoRARegistry(variants=merged)

    def list_names(self) -> list[str]:
        return sorted(self.variants.keys())

    def get(self, name: str) -> LoRAVariant:
        key = (name or "").strip()
        if key not in self.variants:
            raise KeyError(f"Unknown LoRA variant: {name}")
        return self.variants[key]
