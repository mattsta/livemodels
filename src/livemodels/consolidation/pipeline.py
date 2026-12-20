"""
Consolidation: merge a LoRA adapter into a new standalone base model.

Steps:

1. **Merge.** Load base + adapter, record logits on probe prompts, merge the
   adapter weights in place (``merge_and_unload``), record logits again.
2. **Merge fidelity check.** The merged model must reproduce base+LoRA: the
   max absolute logit difference on the probes must be below
   ``evaluation.merge_max_logit_diff``. This catches dtype/rounding problems
   and incompatible adapters before anything is promoted.
3. **Save** the merged weights and tokenizer.
4. **Optional replay fine-tune** (``consolidation.replay_ratio > 0``): a short
   full-parameter fine-tune on recent high-quality examples. Anchor-set loss is
   measured before and after; the run fails if it regresses more than
   ``evaluation.max_anchor_regression``.
5. **Register** the new version in the model registry.

Merging happens on CPU in the base model's native dtype, so it needs roughly one
copy of the model in system RAM (no GPU required).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from livemodels.core.events import Event, EventBus
from livemodels.evaluation.compare import compare_losses
from livemodels.evaluation.loss import compute_losses
from livemodels.modeling import ModelLoadOptions, load_causal_lm, load_tokenizer, quiet_trainer
from livemodels.storage.models_registry import ModelRegistry
from livemodels.torch_device import empty_torch_cache
from livemodels.training.formatter import ChatFormat, TrainingExample
from livemodels.training.rendering import sft_record, sft_records, tokenize_for_loss

log = logging.getLogger(__name__)


@dataclass
class ConsolidationConfig:
    """
    Consolidation settings.

    Attributes:
        replay_ratio: Fraction of provided examples used for a replay fine-tune (0 disables)
        consolidation_learning_rate: Learning rate for the replay fine-tune
        consolidation_epochs: Epochs for the replay fine-tune
        batch_size: Batch size for the replay fine-tune
        max_seq_length: Max sequence length for the replay fine-tune
        train_on_inputs: Compute loss on prompts during replay
        enable_validation: Run merge-fidelity and anchor checks
        merge_max_logit_diff: Max |logit| difference between merged and base+LoRA
        merge_min_top1_agreement: Min argmax-token agreement after casting to the saved dtype
        save_dtype: "native" saves in the base model's dtype; "float32" keeps full precision
        max_anchor_regression: Max relative anchor NLL increase from replay (None disables)
        probe_count: Number of prompts used for the merge-fidelity check
        chat_format: Rendering for replay/probe examples
    """

    replay_ratio: float = 0.0
    consolidation_learning_rate: float = 1e-6
    consolidation_epochs: int = 1
    batch_size: int = 1
    max_seq_length: int = 2048
    train_on_inputs: bool = False
    enable_validation: bool = True
    merge_max_logit_diff: float = 0.5
    merge_min_top1_agreement: float = 0.90
    save_dtype: str = "native"  # "native" (base model dtype) or "float32"
    max_anchor_regression: float | None = 0.10
    probe_count: int = 4
    chat_format: ChatFormat = ChatFormat.AUTO


@dataclass
class ConsolidationResult:
    success: bool
    new_version: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None


class ConsolidationPipeline:
    """Merge a LoRA into its base model with validation gates."""

    def __init__(
        self,
        model_registry: ModelRegistry,
        event_bus: EventBus,
        config: ConsolidationConfig | None = None,
        work_dir: Path | None = None,
        load_options: ModelLoadOptions | None = None,
    ):
        self.registry = model_registry
        self.events = event_bus
        self.config = config or ConsolidationConfig()
        self.work_dir = work_dir
        self.load_options = load_options or ModelLoadOptions()

    async def consolidate(
        self,
        base_model_path: Path | str,
        lora_path: Path,
        output_path: Path,
        replay_examples: list[TrainingExample] | None = None,
        probe_examples: list[TrainingExample] | None = None,
    ) -> ConsolidationResult:
        """Run the full pipeline. Never raises; failures are reported in the result."""
        base = str(base_model_path)
        self.events.publish(
            Event("consolidation_started", {"base_model": base, "lora_path": str(lora_path)})
        )
        metrics: dict[str, Any] = {}
        try:
            probes = (
                list(probe_examples or [])[: self.config.probe_count]
                or list(replay_examples or [])[: self.config.probe_count]
            )
            self.events.publish(Event("consolidation_merging"))
            fidelity = self._merge(base, lora_path, output_path, probes)
            metrics["merge_fidelity"] = fidelity
            self.events.publish(
                Event("consolidation_merged", {"merged_path": str(output_path), **fidelity})
            )
            if self.config.enable_validation:
                failure = self._fidelity_failure(fidelity)
                if failure:
                    return self._fail(failure, metrics)

            replay = list(replay_examples or [])
            if replay and self.config.replay_ratio > 0:
                count = max(1, int(len(replay) * self.config.replay_ratio))
                self.events.publish(Event("consolidation_replay_started", {"examples": count}))
                replay_metrics = self._replay_finetune(output_path, replay[:count], probes)
                metrics["replay"] = replay_metrics
                self.events.publish(
                    Event("consolidation_replay_complete", {"metrics": replay_metrics})
                )
                change = replay_metrics.get("anchor_relative_change")
                limit = self.config.max_anchor_regression
                if (
                    self.config.enable_validation
                    and limit is not None
                    and change is not None
                    and change > limit
                ):
                    return self._fail(
                        f"replay fine-tune regressed anchor loss by {change:+.1%} (> {limit:.0%})",
                        metrics,
                    )

            version = await self.registry.register_base_model(
                output_path,
                metadata={
                    "consolidation": True,
                    "source_base": base,
                    "source_lora": str(lora_path),
                    "consolidated_at": datetime.now().isoformat(),
                    "metrics": metrics,
                },
            )
            self.events.publish(
                Event("consolidation_complete", {"version": version, "path": str(output_path)})
            )
            return ConsolidationResult(success=True, new_version=version, metrics=metrics)
        except Exception as exc:
            log.exception("consolidation failed")
            return self._fail(f"error: {exc}", metrics, error_type=type(exc).__name__)

    def _fidelity_failure(self, fidelity: dict[str, Any]) -> str | None:
        diff = fidelity.get("max_abs_logit_diff")
        if diff is not None and diff > self.config.merge_max_logit_diff:
            return (
                f"merge fidelity check failed (fp32): max |Δlogit| {diff:.4f} > "
                f"{self.config.merge_max_logit_diff}"
            )
        agreement = fidelity.get("saved_top1_agreement")
        if agreement is not None and agreement < self.config.merge_min_top1_agreement:
            return (
                f"saving in {fidelity['saved_dtype']} changes {1 - agreement:.1%} of next-token "
                f"predictions (min agreement {self.config.merge_min_top1_agreement:.0%}); "
                "set consolidation.save_dtype: float32"
            )
        return None

    def _fail(
        self, reason: str, metrics: dict[str, Any], error_type: str | None = None
    ) -> ConsolidationResult:
        self.events.publish(
            Event("consolidation_failed", {"error": reason, "error_type": error_type})
        )
        return ConsolidationResult(success=False, reason=reason, metrics=metrics)

    # ------------------------------------------------------------------ merge

    def _merge(
        self, base: str, lora_path: Path, output_path: Path, probes: list[TrainingExample]
    ) -> dict[str, Any]:
        import torch
        from peft import PeftModel
        from transformers import AutoConfig

        base_config = AutoConfig.from_pretrained(
            base, trust_remote_code=self.load_options.trust_remote_code
        )
        native = getattr(base_config, "dtype", None) or base_config.to_dict().get("torch_dtype")
        native_dtype = str(native).replace("torch.", "") if native is not None else "float32"
        if native_dtype not in {"float32", "float16", "bfloat16"}:
            native_dtype = "float32"
        save_dtype = native_dtype if self.config.save_dtype == "native" else "float32"
        tokenizer = load_tokenizer(base, trust_remote_code=self.load_options.trust_remote_code)
        # Merge in fp32: adding LoRA deltas directly into bf16/fp16 weights loses precision.
        model = load_causal_lm(
            base,
            device="cpu",
            dtype="float32",
            trust_remote_code=self.load_options.trust_remote_code,
        )
        peft_model = PeftModel.from_pretrained(model, str(lora_path), torch_device="cpu")
        peft_model.to("cpu").eval()

        inputs = self._probe_inputs(probes, tokenizer)
        before = [self._logits(peft_model, ids) for ids in inputs]
        merged = peft_model.merge_and_unload()
        merged.eval()
        after = [self._logits(merged, ids) for ids in inputs]
        metrics: dict[str, Any] = {
            "probes": len(inputs),
            "native_dtype": native_dtype,
            "saved_dtype": save_dtype,
            **_logit_agreement(before, after, prefix=""),
        }
        if save_dtype != "float32":
            merged = merged.to(getattr(torch, save_dtype))
            cast = [self._logits(merged, ids) for ids in inputs]
            metrics.update(_logit_agreement(before, cast, prefix="saved_"))
            del cast

        output_path.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(output_path), safe_serialization=True)
        tokenizer.save_pretrained(str(output_path))
        del model, peft_model, merged, before, after
        empty_torch_cache(torch=torch)
        return metrics

    def _probe_inputs(self, probes: list[TrainingExample], tokenizer: Any) -> list[list[int]]:
        inputs = []
        for ex in probes:
            ids, _ = tokenize_for_loss(
                sft_record(ex, self.config.chat_format, tokenizer), tokenizer, max_length=256
            )
            inputs.append(ids)
        if not inputs:
            inputs.append(
                _as_list(tokenizer("The quick brown fox jumps over the lazy dog.")["input_ids"])
            )
        return inputs

    @staticmethod
    def _logits(model: Any, ids: list[int]) -> Any:
        import torch

        with torch.no_grad():
            return model(input_ids=torch.tensor([ids])).logits[0].float()

    # ----------------------------------------------------------------- replay

    def _replay_finetune(
        self, model_path: Path, examples: list[TrainingExample], probes: list[TrainingExample]
    ) -> dict[str, Any]:
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer

        from livemodels.evaluation.evaluator import load_anchor_examples
        from livemodels.modeling import resolve_training_precision

        precision = resolve_training_precision("auto", self.load_options.device)
        tokenizer = load_tokenizer(
            str(model_path), trust_remote_code=self.load_options.trust_remote_code
        )
        model = load_causal_lm(
            str(model_path),
            device=self.load_options.device,
            dtype=precision.load_dtype,
            trust_remote_code=self.load_options.trust_remote_code,
        )
        anchors = load_anchor_examples("builtin")
        anchor_records = [sft_record(a, ChatFormat.AUTO, tokenizer) for a in anchors]
        before = compute_losses(model, tokenizer, anchor_records)

        args = SFTConfig(
            output_dir=str(model_path / "replay_checkpoints"),
            num_train_epochs=self.config.consolidation_epochs,
            per_device_train_batch_size=self.config.batch_size,
            learning_rate=self.config.consolidation_learning_rate,
            save_strategy="no",
            report_to="none",
            bf16=precision.bf16,
            # Keep the Trainer on the device we resolved (it would otherwise pick MPS on its own).
            use_cpu=precision.device == "cpu",
            fp16=precision.fp16,
            max_length=self.config.max_seq_length,
            completion_only_loss=not self.config.train_on_inputs,
            disable_tqdm=True,
        )
        trainer = SFTTrainer(
            model=model,
            args=args,
            train_dataset=Dataset.from_list(
                sft_records(examples, self.config.chat_format, tokenizer)
            ),
            processing_class=tokenizer,
        )
        quiet_trainer(trainer)
        output = trainer.train()
        after = compute_losses(model, tokenizer, anchor_records)
        trainer.save_model(str(model_path))
        tokenizer.save_pretrained(str(model_path))
        comparison = compare_losses(
            before, after, baseline_name="merged", candidate_name="replayed"
        )
        del model, trainer
        empty_torch_cache()
        metrics: dict[str, Any] = {
            "replay_examples": len(examples),
            "anchors": comparison.to_dict(),
        }
        metrics["anchor_relative_change"] = comparison.relative_change
        metrics.update(getattr(output, "metrics", {}) or {})
        return metrics


def _as_list(ids: Any) -> list[int]:
    return [int(i) for i in (ids[0] if ids and isinstance(ids[0], list) else ids)]


def _logit_agreement(reference: list[Any], other: list[Any], *, prefix: str) -> dict[str, float]:
    """Max |Δlogit| and top-1 (argmax) token agreement between two sets of logits."""
    max_diff = 0.0
    agree = total = 0
    for a, b in zip(reference, other, strict=True):
        b = b.float()
        max_diff = max(max_diff, float((a - b).abs().max()))
        agree += int((a.argmax(-1) == b.argmax(-1)).sum())
        total += int(a.shape[0])
    return {
        f"{prefix}max_abs_logit_diff": max_diff,
        f"{prefix}top1_agreement": agree / total if total else 1.0,
    }
