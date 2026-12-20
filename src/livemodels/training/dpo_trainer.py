"""
DPO (Direct Preference Optimization) LoRA training.

Trains a LoRA adapter on human-approved preference pairs with TRL's
``DPOTrainer``. With a PEFT config and ``ref_model=None``, TRL uses the frozen
base model (adapters disabled) as the implicit reference policy, so only one
copy of the weights is held in memory.

Pairs created by LiveModels carry their structured chat context in
``metadata["prompt_messages"]``; those are rendered with the model's own chat
template (see :mod:`livemodels.training.rendering`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from livemodels.modeling import (
    ModelLoadOptions,
    TrainingPrecision,
    load_causal_lm,
    load_tokenizer,
    quiet_trainer,
    resolve_training_precision,
)
from livemodels.torch_device import empty_torch_cache
from livemodels.training.lora_trainer import LoRAConfig
from livemodels.training.preference import PreferencePair
from livemodels.training.rendering import dpo_record

log = logging.getLogger(__name__)


@dataclass
class DPOConfig:
    """DPO-specific settings."""

    beta: float = 0.1
    max_length: int = 2048


@dataclass
class DPOTrainingConfig:
    """Optimizer / schedule hyperparameters for DPO."""

    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-6
    epochs: int = 1
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    weight_decay: float = 0.0
    logging_steps: int = 10
    precision: str = "auto"
    seed: int = 42


@dataclass
class DPOResult:
    output_dir: Path
    metrics: dict[str, Any]


class DPOLoRATrainer:
    """Train a LoRA adapter with DPO on preference pairs."""

    def __init__(
        self,
        base_model_path: str,
        output_dir: Path,
        lora_config: LoRAConfig | None = None,
        dpo_config: DPOConfig | None = None,
        training_config: DPOTrainingConfig | None = None,
        load_options: ModelLoadOptions | None = None,
    ) -> None:
        self.base_model_path = base_model_path
        self.output_dir = Path(output_dir)
        self.lora_config = lora_config or LoRAConfig()
        self.dpo_config = dpo_config or DPOConfig()
        self.training_config = training_config or DPOTrainingConfig()
        self.load_options = load_options or ModelLoadOptions()
        self._model: Any = None
        self._tokenizer: Any = None
        self._precision: TrainingPrecision | None = None

    @property
    def precision(self) -> TrainingPrecision:
        if self._precision is None:
            self._precision = resolve_training_precision(
                self.training_config.precision, self.load_options.device
            )
        return self._precision

    def _load_model_and_tokenizer(self) -> None:
        if self._model is not None:
            return
        self._tokenizer = load_tokenizer(
            self.base_model_path, trust_remote_code=self.load_options.trust_remote_code
        )
        self._model = load_causal_lm(
            self.base_model_path,
            device=self.load_options.device,
            dtype=self.precision.load_dtype,
            quantization=self.load_options.quantization,
            trust_remote_code=self.load_options.trust_remote_code,
        )
        if self.load_options.quantization != "none":
            from peft import prepare_model_for_kbit_training

            self._model = prepare_model_for_kbit_training(self._model)

    def build_records(self, pairs: list[PreferencePair]) -> list[dict[str, Any]]:
        """Render pairs into TRL DPO records (exposed for dry runs and tests)."""
        self._load_tokenizer_only()
        records = [
            dpo_record(p.prompt, p.chosen, p.rejected, p.metadata, self._tokenizer) for p in pairs
        ]
        shapes = {isinstance(r["prompt"], list) for r in records}
        if len(shapes) > 1:
            # Mixed legacy/structured pairs: fall back to text for all of them.
            records = [
                dpo_record(p.prompt, p.chosen, p.rejected, None, self._tokenizer) for p in pairs
            ]
        return records

    def _load_tokenizer_only(self) -> None:
        if self._tokenizer is None:
            self._tokenizer = load_tokenizer(
                self.base_model_path, trust_remote_code=self.load_options.trust_remote_code
            )

    def train_dpo(self, pairs: list[PreferencePair]) -> DPOResult:
        if not pairs:
            raise ValueError("No preference pairs provided")

        from datasets import Dataset
        from peft import LoraConfig as PeftLoraConfig
        from trl import DPOConfig as TRLDPOConfig
        from trl import DPOTrainer

        self._load_model_and_tokenizer()
        precision = self.precision
        self.output_dir.mkdir(parents=True, exist_ok=True)

        dataset = Dataset.from_list(self.build_records(pairs))
        tc = self.training_config
        args = TRLDPOConfig(
            output_dir=str(self.output_dir / "checkpoints"),
            num_train_epochs=tc.epochs,
            per_device_train_batch_size=tc.batch_size,
            gradient_accumulation_steps=tc.gradient_accumulation_steps,
            learning_rate=tc.learning_rate,
            warmup_steps=tc.warmup_ratio,  # transformers 5: a float in [0, 1) is a ratio of total steps
            max_grad_norm=tc.max_grad_norm,
            weight_decay=tc.weight_decay,
            logging_steps=tc.logging_steps,
            save_strategy="no",
            report_to="none",
            bf16=precision.bf16,
            # Keep the Trainer on the device we resolved (it would otherwise pick MPS on its own).
            use_cpu=precision.device == "cpu",
            fp16=precision.fp16,
            seed=tc.seed,
            beta=self.dpo_config.beta,
            max_length=self.dpo_config.max_length,
            disable_tqdm=True,
        )
        targets: str | list[str] = self.lora_config.target_modules
        if targets == ["all-linear"]:
            targets = "all-linear"
        peft_config = PeftLoraConfig(
            r=self.lora_config.rank,
            lora_alpha=self.lora_config.alpha,
            lora_dropout=self.lora_config.dropout,
            target_modules=targets,
            bias=self.lora_config.bias,
            task_type="CAUSAL_LM",
        )
        trainer = DPOTrainer(
            model=self._model,
            ref_model=None,
            args=args,
            train_dataset=dataset,
            processing_class=self._tokenizer,
            peft_config=peft_config,
        )
        quiet_trainer(trainer)
        try:
            output = trainer.train()
            trainer.save_model(str(self.output_dir))
            self._tokenizer.save_pretrained(str(self.output_dir))
            metrics: dict[str, Any] = dict(getattr(output, "metrics", {}) or {})
            history = trainer.state.log_history
            for key in ("rewards/accuracies", "rewards/margins", "loss"):
                values = [h[key] for h in history if key in h]
                if values:
                    metrics[f"last_{key.replace('/', '_')}"] = values[-1]
            metrics["pairs"] = len(pairs)
            metrics["precision"] = precision.describe()
            return DPOResult(output_dir=self.output_dir, metrics=metrics)
        finally:
            self.cleanup()

    def cleanup(self) -> None:
        self._model = None
        self._tokenizer = None
        empty_torch_cache()
