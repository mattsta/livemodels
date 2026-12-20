"""
LoRA supervised fine-tuning (SFT).

Trains a LoRA adapter on :class:`TrainingExample` objects using TRL's
``SFTTrainer`` with completion-only loss, then evaluates the result against a
held-out split, an anchor set and generation smoke checks (see
:mod:`livemodels.evaluation`).

The trainer keeps the frozen base model in memory between runs (the background
worker trains repeatedly). After every run the PEFT wrapper is removed with
``unload()`` so the next run starts from a clean base model rather than stacking
adapters.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from livemodels.evaluation import (
    HOLDOUT_FILENAME,
    REPORT_FILENAME,
    AdapterEvaluator,
    EvaluationOptions,
    EvaluationReport,
    load_anchor_examples,
    split_holdout,
    write_examples_jsonl,
)
from livemodels.modeling import (
    ModelLoadOptions,
    TrainingPrecision,
    load_causal_lm,
    load_tokenizer,
    module_device,
    quiet_trainer,
    resolve_training_precision,
)
from livemodels.torch_device import empty_torch_cache
from livemodels.training.formatter import ChatFormat, TrainingExample
from livemodels.training.rendering import sft_records

log = logging.getLogger(__name__)

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass
class LoRAConfig:
    """
    LoRA adapter shape.

    Attributes:
        rank: LoRA rank (r); higher = more capacity
        alpha: Scaling factor, usually 2*rank
        dropout: Dropout probability on LoRA layers
        target_modules: Module names to adapt, or ``["all-linear"]``
        bias: Bias training ("none", "all", "lora_only")
    """

    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(DEFAULT_TARGET_MODULES))
    bias: str = "none"


@dataclass
class TrainingConfig:
    """Optimizer / schedule hyperparameters for one training run."""

    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    epochs: int = 3
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    logging_steps: int = 10
    max_seq_length: int = 2048
    precision: str = "auto"  # auto|bf16|fp16|fp32
    seed: int = 42
    gradient_checkpointing: bool = False


ProgressCallback = Callable[[int, int, dict[str, Any]], None]


@dataclass
class EvaluationPlan:
    """What to evaluate after training (all optional)."""

    enabled: bool = True
    holdout_fraction: float = 0.1
    min_examples_for_holdout: int = 5
    anchors: str | None = "builtin"
    baseline_lora: Path | None = None
    options: EvaluationOptions = field(default_factory=EvaluationOptions)


@dataclass
class TrainingResult:
    """Result of a training run."""

    output_dir: Path
    metrics: dict[str, Any]
    evaluation: EvaluationReport | None = None
    train_examples: int = 0
    holdout_examples: int = 0

    @property
    def validation_passed(self) -> bool:
        return self.evaluation.passed if self.evaluation else True

    @property
    def validation(self) -> dict[str, Any] | None:
        return self.evaluation.to_dict() if self.evaluation else None


class LoRATrainer:
    """
    Train LoRA adapters with SFT.

    Example:
        >>> trainer = LoRATrainer("HuggingFaceTB/SmolLM2-135M-Instruct", Path("./my-lora"))
        >>> result = trainer.train_sft(examples)
        >>> result.evaluation.summary()
        'PASS'
    """

    def __init__(
        self,
        base_model_path: str,
        output_dir: Path,
        lora_config: LoRAConfig | None = None,
        training_config: TrainingConfig | None = None,
        chat_format: ChatFormat | None = ChatFormat.AUTO,
        train_on_inputs: bool = False,
        load_options: ModelLoadOptions | None = None,
    ):
        self.base_model_path = base_model_path
        self.output_dir = Path(output_dir)
        self.lora_config = lora_config or LoRAConfig()
        self.training_config = training_config or TrainingConfig()
        self.chat_format = chat_format
        self.train_on_inputs = train_on_inputs
        self.load_options = load_options or ModelLoadOptions()

        self._model: Any = None
        self._tokenizer: Any = None
        self._precision: TrainingPrecision | None = None

    # ------------------------------------------------------------------ loading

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
        precision = self.precision
        log.info("training precision %s", precision.describe())
        self._tokenizer = load_tokenizer(
            self.base_model_path, trust_remote_code=self.load_options.trust_remote_code
        )
        self._model = load_causal_lm(
            self.base_model_path,
            device=self.load_options.device,
            dtype=precision.load_dtype,
            quantization=self.load_options.quantization,
            trust_remote_code=self.load_options.trust_remote_code,
        )
        if self.load_options.quantization != "none":
            from peft import prepare_model_for_kbit_training

            self._model = prepare_model_for_kbit_training(self._model)

    def _peft_config(self) -> Any:
        from peft import LoraConfig as PeftLoraConfig

        targets: str | list[str] = self.lora_config.target_modules
        if targets == ["all-linear"]:
            targets = "all-linear"
        return PeftLoraConfig(
            r=self.lora_config.rank,
            lora_alpha=self.lora_config.alpha,
            lora_dropout=self.lora_config.dropout,
            target_modules=targets,
            bias=self.lora_config.bias,
            task_type="CAUSAL_LM",
        )

    # ----------------------------------------------------------------- training

    def train_sft(
        self,
        examples: list[TrainingExample],
        progress_callback: ProgressCallback | None = None,
        output_dir: Path | None = None,
        resume_from_lora: Path | None = None,
        evaluation: EvaluationPlan | None = None,
    ) -> TrainingResult:
        """
        Train a LoRA adapter and evaluate it.

        Args:
            examples: Training examples (a deterministic holdout split is taken
                from these when evaluation is enabled)
            progress_callback: Called with (step, total_steps, logs) on each log event
            output_dir: Override output directory for this run
            resume_from_lora: Continue training from an existing adapter
            evaluation: Post-training evaluation plan (default: enabled)

        Returns:
            TrainingResult with metrics and the evaluation report
        """
        if not examples:
            raise ValueError("No training examples provided")

        from datasets import Dataset
        from peft import PeftModel, get_peft_model
        from trl import SFTConfig, SFTTrainer

        plan = evaluation or EvaluationPlan()
        out_dir = Path(output_dir) if output_dir else self.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        train_examples, holdout = (
            split_holdout(
                examples,
                plan.holdout_fraction,
                min_examples=plan.min_examples_for_holdout,
            )
            if plan.enabled
            else (list(examples), [])
        )

        self._load_model_and_tokenizer()
        tokenizer = self._tokenizer
        precision = self.precision

        if resume_from_lora:
            if not Path(resume_from_lora).exists():
                raise FileNotFoundError(f"LoRA path not found: {resume_from_lora}")
            model = PeftModel.from_pretrained(
                self._model,
                str(resume_from_lora),
                is_trainable=True,
                torch_device=module_device(self._model),
            )
        else:
            model = get_peft_model(self._model, self._peft_config())

        try:
            dataset = Dataset.from_list(sft_records(train_examples, self.chat_format, tokenizer))
            tc = self.training_config
            args = SFTConfig(
                output_dir=str(out_dir / "checkpoints"),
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
                activation_checkpointing=tc.gradient_checkpointing,  # transformers 5 name
                max_length=tc.max_seq_length,
                packing=False,
                completion_only_loss=not self.train_on_inputs,
                dataset_num_proc=None,
                disable_tqdm=True,
            )
            trainer = SFTTrainer(
                model=model,
                args=args,
                train_dataset=dataset,
                processing_class=tokenizer,
            )
            quiet_trainer(trainer)
            if progress_callback:
                trainer.add_callback(_progress_callback(progress_callback))

            train_output = trainer.train()
            metrics: dict[str, Any] = dict(getattr(train_output, "metrics", {}) or {})
            metrics["global_step"] = trainer.state.global_step
            metrics["train_examples"] = len(train_examples)
            metrics["holdout_examples"] = len(holdout)
            metrics["precision"] = precision.describe()
            losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
            if losses:
                metrics["first_logged_loss"] = losses[0]
                metrics["last_logged_loss"] = losses[-1]

            model.save_pretrained(str(out_dir))
            tokenizer.save_pretrained(str(out_dir))
            if holdout:
                write_examples_jsonl(out_dir / HOLDOUT_FILENAME, holdout)

            report = None
            if plan.enabled:
                report = self._evaluate(model, plan, holdout, train_examples)
                report.metadata.update(
                    {"output_dir": str(out_dir), "base_model": self.base_model_path}
                )
                report.write_json(out_dir / REPORT_FILENAME)

            return TrainingResult(
                output_dir=out_dir,
                metrics=metrics,
                evaluation=report,
                train_examples=len(train_examples),
                holdout_examples=len(holdout),
            )
        finally:
            # Remove LoRA layers so the cached base model is clean for the next run.
            self._model = model.unload()
            empty_torch_cache()

    def _evaluate(
        self,
        model: Any,
        plan: EvaluationPlan,
        holdout: list[TrainingExample],
        train_examples: list[TrainingExample],
    ) -> EvaluationReport:
        baseline = "base"
        if plan.baseline_lora and Path(plan.baseline_lora).exists():
            model.load_adapter(
                str(plan.baseline_lora),
                adapter_name="baseline",
                torch_device=module_device(model),
            )
            baseline = "baseline"
        evaluator = AdapterEvaluator(
            model, self._tokenizer, chat_format=self.chat_format, options=plan.options
        )
        try:
            return evaluator.evaluate(
                candidate="default",
                baseline=baseline,
                holdout=holdout,
                anchors=load_anchor_examples(plan.anchors),
                smoke_examples=holdout or train_examples,
                metadata={"baseline_lora": str(plan.baseline_lora) if plan.baseline_lora else None},
            )
        finally:
            if baseline == "baseline":
                model.set_adapter("default")
                model.delete_adapter("baseline")

    def cleanup(self) -> None:
        """Release the cached base model and accelerator memory."""
        self._model = None
        self._tokenizer = None
        empty_torch_cache()


def _progress_callback(fn: ProgressCallback) -> Any:
    """Wrap a plain function as a transformers ``TrainerCallback`` (``on_log`` only)."""
    from transformers import TrainerCallback

    class _Progress(TrainerCallback):  # type: ignore[misc]
        def on_log(
            self, args: Any, state: Any, control: Any, logs: Any = None, **kwargs: Any
        ) -> None:
            if logs:
                fn(int(state.global_step), int(state.max_steps), dict(logs))

    return _Progress()
