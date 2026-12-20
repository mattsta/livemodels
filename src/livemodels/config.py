"""
Configuration for LiveModels.

Configuration is resolved in this order (later wins):

1. Built-in defaults (this module)
2. A YAML file (``livemodels --config path.yaml`` or ``LIVEMODELS_CONFIG``)
3. Environment variables: ``LIVEMODELS_<SECTION>__<KEY>``, e.g.
   ``LIVEMODELS_MODEL__MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct``

Every section rejects unknown keys, so a typo in YAML is an error rather than a
silently ignored setting. Run ``livemodels config show`` to print the effective
configuration and ``livemodels config validate FILE`` to check a file.

The full reference (generated from this module) is in ``docs/CONFIGURATION.md``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

log = logging.getLogger(__name__)

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


class Section(BaseModel):
    """Base for config sections: strict keys, validate on assignment."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------- model


class ModelConfig(Section):
    """Base model and inference defaults."""

    engine: Literal["transformers", "vllm"] = Field(
        "transformers", description="Inference backend. vllm requires Linux + CUDA."
    )
    model_path: str = Field(DEFAULT_MODEL, description="Hugging Face model ID or local path.")
    lora_path: str | None = Field(
        None, description="Adapter to load at startup (overridden by the promoted adapter)."
    )
    device: Literal["auto", "cuda", "mps", "cpu"] = Field(
        "auto", description="auto picks cuda > mps > cpu."
    )
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = Field(
        "auto",
        description="Inference weight dtype. auto: bf16/fp16 on GPU, fp16 on MPS, fp32 on CPU.",
    )
    trust_remote_code: bool = Field(
        False,
        description="Allow model repos to execute custom Python code. Only enable for trusted models.",
    )
    max_tokens: int = Field(512, ge=1, description="Default max new tokens per response.")
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)


# ------------------------------------------------------------------------- storage


class StorageConfig(Section):
    """Where state lives. Paths default to subdirectories of ``data_dir``."""

    data_dir: Path = Field(Path("livemodels-data"), description="Root for all local state.")
    db_url: str = Field(
        "",
        description="SQLAlchemy async URL. Default: sqlite+aiosqlite:///<data_dir>/livemodels.db",
    )
    models_dir: Path = Field(Path(), description="Consolidated models. Default: <data_dir>/models")
    loras_dir: Path = Field(Path(), description="Trained adapters. Default: <data_dir>/loras")
    conversations_dir: Path = Field(
        Path(), description="Conversation exports. Default: <data_dir>/conversations"
    )

    @model_validator(mode="before")
    @classmethod
    def _derive_paths(cls, data: Any) -> Any:
        data = dict(data or {})
        root = Path(str(data.get("data_dir") or "livemodels-data")).expanduser()
        data["data_dir"] = root
        for key, sub in (
            ("models_dir", "models"),
            ("loras_dir", "loras"),
            ("conversations_dir", "conversations"),
        ):
            value = "" if data.get(key) is None else str(data.get(key))
            data[key] = Path(value).expanduser() if value not in ("", ".") else root / sub
        if not data.get("db_url"):
            data["db_url"] = f"sqlite+aiosqlite:///{root / 'livemodels.db'}"
        return data


# ------------------------------------------------------------------------ serving


class VLLMConfig(Section):
    """vLLM engine settings (Linux + CUDA only)."""

    tensor_parallel_size: int = Field(1, ge=1)
    gpu_memory_utilization: float = Field(0.9, gt=0.0, le=1.0)
    max_model_len: int | None = Field(None, ge=1)
    swap_space: int = Field(4, ge=1, description="CPU swap space in GiB.")
    enable_lora: bool = True
    max_loras: int = Field(4, ge=1)
    max_lora_rank: int = Field(64, ge=1)
    enforce_eager: bool = False


class APIConfig(Section):
    """HTTP API security and access policy."""

    require_api_key: bool = Field(False, description="Require an API key for /v1/* endpoints.")
    api_keys: list[str] = Field(default_factory=list, description="Accepted client keys.")
    admin_api_keys: list[str] = Field(
        default_factory=list,
        description="Keys allowed to call admin endpoints (worker trigger, experiment reset, "
        "adapter promotion/rollback). If empty, admin endpoints accept api_keys.",
    )
    api_key_header: str = "X-API-Key"
    adapter_watch_seconds: int = Field(
        15,
        ge=0,
        description="How often the server checks for a newly promoted adapter (0 disables).",
    )
    allow_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost", "http://127.0.0.1"]
    )
    allow_credentials: bool = False
    allow_methods: list[str] = Field(default_factory=lambda: ["GET", "POST", "OPTIONS"])
    allow_headers: list[str] = Field(
        default_factory=lambda: ["Authorization", "Content-Type", "X-API-Key"]
    )
    rate_limit_enabled: bool = False
    rate_limit_requests_per_minute: int = Field(120, ge=1)
    trust_x_forwarded_for: bool = Field(
        False, description="Use X-Forwarded-For for client identity (only behind a trusted proxy)."
    )

    @field_validator("api_keys", "admin_api_keys")
    @classmethod
    def _strip_keys(cls, v: list[str]) -> list[str]:
        return [key.strip() for key in v if key and key.strip()]

    @model_validator(mode="after")
    def _check(self) -> APIConfig:
        if self.require_api_key and not self.api_keys:
            raise ValueError("api.require_api_key is true but api.api_keys is empty")
        if "*" in self.allow_origins and self.allow_credentials:
            raise ValueError("api.allow_credentials cannot be true when allow_origins contains '*'")
        return self


# ----------------------------------------------------------------------- training

SimilarityBackend = Literal["hash", "sequence", "transformers", "sentence_transformers"]


class SelectionConfig(Section):
    """Active-learning selection of queued examples before training."""

    enabled: bool = False
    max_examples: int = Field(0, ge=0, description="0 = no limit.")
    dedupe_similarity: float = Field(0.92, ge=0.0, le=1.0)
    diversity_ratio: float = Field(0.3, ge=0.0, le=1.0)
    diversity_pool_size: int = Field(0, ge=0, description="0 = no limit.")
    backend: SimilarityBackend = "hash"
    embedding_model: str | None = None
    embedding_dim: int = Field(256, ge=8)
    embedding_device: str = "cpu"
    text_mode: Literal["prompt", "prompt_completion"] = "prompt"
    unselected_action: Literal["release", "discard"] = "release"
    signal_weights: dict[str, float] = Field(
        default_factory=lambda: {
            "correction": 1.0,
            "positive_feedback": 0.5,
            "negative_feedback": -0.3,
            "resolved_outcome": 0.2,
        }
    )


class TrainingConfig(Section):
    """LoRA training and the always-on training loop."""

    # Optimization
    batch_size: int = Field(4, ge=1)
    gradient_accumulation_steps: int = Field(4, ge=1)
    learning_rate: float = Field(1e-4, gt=0)
    epochs: int = Field(3, ge=1)
    warmup_ratio: float = Field(0.1, ge=0.0, lt=1.0)
    max_seq_length: int = Field(2048, ge=32)
    precision: Literal["auto", "bf16", "fp16", "fp32"] = Field(
        "auto", description="auto: bf16 (or fp16) AMP on CUDA, fp32 on MPS/CPU."
    )
    quantization: Literal["none", "4bit", "8bit"] = Field(
        "none", description="QLoRA-style quantized base weights (CUDA + bitsandbytes only)."
    )
    gradient_checkpointing: bool = False
    seed: int = 42

    # LoRA shape
    lora_rank: int = Field(16, ge=1)
    lora_alpha: int = Field(32, ge=1)
    lora_dropout: float = Field(0.05, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        description='Module names to adapt; ["all-linear"] targets every linear layer.',
    )

    # Data formatting
    chat_format: Literal["auto", "chatml", "llama", "alpaca", "zephyr"] = Field(
        "auto",
        description="auto renders training data with the model's own chat template "
        "(matches inference). Explicit templates are for models without one.",
    )
    train_on_inputs: bool = Field(False, description="Also compute loss on prompt tokens.")
    max_context_turns: int = Field(10, ge=1)

    # Always-on loop
    auto_enqueue: bool = Field(False, description="Queue every assistant reply for training.")
    auto_train: bool = Field(False, description="Run the background training worker.")
    trigger_type: Literal["time", "data_volume", "adaptive", "manual"] = "time"
    training_interval_hours: int = Field(24, ge=1)
    min_examples_for_training: int = Field(100, ge=1)
    max_examples_per_batch: int = Field(1000, ge=1)
    queue_lease_seconds: int = Field(3600, ge=1)
    max_queue_attempts: int = Field(3, ge=0)
    poll_interval_seconds: int = Field(60, ge=1)
    rejection_cooldown_seconds: int = Field(
        3600,
        ge=0,
        description="After an adapter fails the gate, wait this long before training again.",
    )

    # Preference pairing (DPO)
    preference_min_similarity: float = Field(0.65, ge=0.0, le=1.0)
    preference_max_pairs_per_context: int = Field(3, ge=1)
    preference_similarity_backend: SimilarityBackend = "hash"
    preference_embedding_model: str | None = None
    preference_embedding_dim: int = Field(256, ge=8)
    preference_embedding_device: str = "cpu"
    dpo_beta: float = Field(0.1, gt=0.0)
    dpo_learning_rate: float = Field(5e-6, gt=0.0)


class EvaluationConfig(Section):
    """Post-training evaluation and promotion gates. See docs/EVALUATION.md."""

    enabled: bool = Field(True, description="Evaluate every trained adapter.")
    gate_promotion: bool = Field(
        True, description="Background worker only promotes adapters that pass the gate."
    )
    holdout_fraction: float = Field(0.1, ge=0.0, lt=1.0)
    min_examples_for_holdout: int = Field(5, ge=2)
    min_holdout_examples: int = Field(
        2, ge=1, description="Fewer held-out examples than this skips the held-out check."
    )
    max_holdout_regression: float = Field(
        0.02, description="Max relative held-out NLL increase vs baseline (0.02 = 2% worse)."
    )
    anchors: str = Field(
        "builtin", description='"builtin", "none", or a path to a JSONL anchor set.'
    )
    max_anchor_regression: float | None = Field(
        0.10,
        description="Max relative anchor NLL increase vs base (forgetting guard); null disables.",
    )
    require_smoke: bool = True
    smoke_sample_size: int = Field(3, ge=0)
    smoke_max_new_tokens: int = Field(64, ge=1)
    smoke_min_chars: int = Field(5, ge=0)
    smoke_max_empty_ratio: float = Field(0.5, ge=0.0, le=1.0)
    smoke_max_echo_ratio: float = Field(0.7, ge=0.0, le=1.0)
    batch_size: int = Field(4, ge=1)
    max_length: int = Field(1024, ge=32)
    merge_max_logit_diff: float = Field(
        0.5,
        gt=0.0,
        description="Consolidation: max |logit| difference between merged and base+LoRA.",
    )
    merge_min_top1_agreement: float = Field(
        0.90,
        ge=0.0,
        le=1.0,
        description="Consolidation: min next-token (argmax) agreement after casting the merged "
        "model to its saved dtype (bf16/fp16 rounding). Use save_dtype: float32 for lossless.",
    )


class ConsolidationConfig(Section):
    """Merging an adapter into a new base model."""

    enabled: bool = True
    max_days_without_consolidation: int = Field(7, ge=1)
    min_gradient_norm: float = 1e-6
    quality_degradation_threshold: float = 0.1
    replay_ratio: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="Fraction of resolved-conversation examples used for an optional full "
        "fine-tune after merging (0 disables; expensive).",
    )
    consolidation_learning_rate: float = Field(1e-6, gt=0.0)
    consolidation_epochs: int = Field(1, ge=1)
    consolidation_batch_size: int = Field(1, ge=1)
    consolidation_max_seq_length: int = Field(2048, ge=32)
    consolidation_train_on_inputs: bool = False
    save_dtype: Literal["native", "float32"] = Field(
        "native", description="Merged model dtype: the base model's native dtype, or float32."
    )


class FilterConfig(Section):
    """Quality and safety filtering of training data."""

    min_message_length: int = Field(10, ge=0)
    max_message_length: int = Field(4000, ge=1)
    require_positive_feedback: bool = False
    enable_deduplication: bool = True
    deduplication_threshold: float = Field(0.95, ge=0.0, le=1.0)
    enable_safety_filter: bool = True
    blocked_patterns: list[str] = Field(
        default_factory=list, description="Regexes; matches are dropped."
    )
    blocked_case_sensitive: bool = False
    policy_block_threshold: float = Field(0.8, ge=0.0, le=1.0)
    policy_min_matches: int = Field(2, ge=1)
    policy_enabled_categories: list[str] = Field(default_factory=list)
    policy_min_confidence: float | None = None
    policy_blocked_actions: list[str] = Field(default_factory=list)
    pii_action: Literal["allow", "redact", "block"] = "redact"
    pii_redaction_format: str = "[REDACTED:{type}]"


# --------------------------------------------------------------- experimental


class MemoryConfig(Section):
    """[Experimental] Per-conversation memory chains."""

    enabled: bool = False
    max_tokens_per_block: int | None = Field(2048, ge=1)
    max_seconds_per_block: float | None = Field(None, gt=0)
    high_resolution_blocks: int = Field(5, ge=1)
    consolidation_factor: int = Field(3, ge=1)
    consolidation_strategy: Literal["newest", "merge", "average"] = Field(
        "merge", description="merge keeps all messages; newest drops older blocks' content."
    )
    consolidation_max_messages: int | None = Field(None, ge=1)
    pruning_enabled: bool = False
    pruning_max_tokens: int | None = None
    pruning_max_blocks: int | None = None
    pruning_max_age_seconds: float | None = None
    pruning_keep_min_blocks: int = Field(1, ge=1)


class MemoryTrainingConfig(Section):
    """[Experimental] Replay memory blocks into training batches."""

    enabled: bool = False
    max_blocks_per_run: int = Field(10, ge=1)
    max_chains_per_run: int = Field(50, ge=1)
    include_consolidated: bool = True
    include_high_res: bool = False
    min_block_age_seconds: float | None = None
    min_reuse_seconds: float | None = 7 * 24 * 60 * 60
    block_order: Literal["oldest_first", "newest_first", "random"] = "oldest_first"
    max_examples_per_block: int | None = Field(None, ge=1)


class PolicyConfig(Section):
    """[Experimental] Inference policy wrapper (clarify / think decisions)."""

    enabled: bool = False
    mode: Literal["off", "compat", "full"] = Field(
        "off", description="compat records decisions only; full acts on them (needs a checkpoint)."
    )
    policy_type: Literal["sambear"] = "sambear"


class SambearConfig(Section):
    """[Experimental] Sambear policy model."""

    checkpoint_path: str | None = Field(
        None, description="Trained policy weights. Required for policy.mode=full."
    )
    embedding_backend: Literal["hash", "transformers"] = "hash"
    embedding_model: str | None = None
    embedding_dim: int = Field(256, ge=8)
    embedding_device: str = "cpu"
    num_streams: int = Field(3, ge=1)
    hidden_dim: int = Field(256, ge=8)
    attention_heads: int = Field(4, ge=1)
    decision_hidden_dim: int = Field(128, ge=8)
    clarify_threshold: float = Field(0.35, ge=0.0, le=1.0)
    think_threshold: float = Field(0.55, ge=0.0, le=1.0)
    max_think_steps: int = Field(2, ge=0)
    internal_max_tokens: int = Field(64, ge=1)
    internal_prompt: str = "Take a moment to think step by step."
    clarify_response: str = "Could you clarify what you need so I can answer precisely?"
    stream_configs: list[dict[str, str]] = Field(
        default_factory=lambda: [
            {"purpose": "public", "suffix": ""},
            {"purpose": "reasoning", "suffix": " Let me think this through."},
            {"purpose": "clarify", "suffix": " Ask for missing details."},
        ]
    )
    temperature_range: tuple[float, float] = (0.5, 1.5)
    top_p_range: tuple[float, float] = (0.8, 0.95)


class MultiStreamConfig(Section):
    """[Experimental] Generate several candidate responses and pick one."""

    enabled: bool = False
    max_streams: int = Field(2, ge=1, le=8)
    selection_mode: Literal["diversity"] = "diversity"
    diversity_weight: float = Field(0.5, ge=0.0, le=1.0)
    embedding_backend: Literal["hash", "transformers"] = "hash"
    embedding_model: str | None = None
    embedding_dim: int = Field(256, ge=8)
    embedding_device: str = "cpu"
    stream_profiles: list[dict[str, Any]] = Field(
        default_factory=lambda: [
            {"name": "public", "weight": 1.0},
            {"name": "alternate", "prompt_suffix": " Provide a different angle.", "weight": 0.9},
        ]
    )


class ExtensionsConfig(Section):
    """
    Plugin loading. Specs are entry-point names or ``module:attr`` references.

    Security: a ``module:attr`` spec imports and executes that module. Treat the
    config file and LIVEMODELS_* environment as trusted code.
    """

    auto_discover_entry_points: bool = True
    inference_engine: str | None = None
    inference_engine_version: str = "1.0"
    policy_engine: str | None = None
    policy_engine_version: str = "1.0"
    quality_filters: list[str] = Field(default_factory=list)
    quality_filter_version: str = "1.0"
    training_selector: str | None = None
    training_selector_version: str = "1.0"

    @field_validator(
        "inference_engine_version",
        "policy_engine_version",
        "quality_filter_version",
        "training_selector_version",
    )
    @classmethod
    def _contract_version(cls, v: str) -> str:
        text = str(v or "").strip()
        parts = text.split(".")
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            raise ValueError("extension contract version must be numeric major.minor, e.g. 1.0")
        return text

    @field_validator("inference_engine", "policy_engine", "training_selector")
    @classmethod
    def _optional_spec(cls, v: str | None) -> str | None:
        return (str(v).strip() or None) if v is not None else None

    @field_validator("quality_filters")
    @classmethod
    def _filter_specs(cls, v: list[str]) -> list[str]:
        return [item.strip() for item in v if str(item).strip()]


class LoggingConfig(Section):
    """Process logging."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    format: Literal["console", "json"] = Field(
        "console", description="json emits one JSON object per line (for log shippers)."
    )

    @field_validator("level", mode="before")
    @classmethod
    def _upper(cls, v: Any) -> Any:
        return v.upper() if isinstance(v, str) else v


# --------------------------------------------------------------------------- root


class Config(BaseSettings):
    """
    Root LiveModels configuration.

    Environment variables use ``LIVEMODELS_<SECTION>__<KEY>`` and override YAML.
    """

    model: ModelConfig = Field(default_factory=ModelConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    consolidation: ConsolidationConfig = Field(default_factory=ConsolidationConfig)
    filter: FilterConfig = Field(default_factory=FilterConfig)
    selection: SelectionConfig = Field(default_factory=SelectionConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    memory_training: MemoryTrainingConfig = Field(default_factory=MemoryTrainingConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    sambear: SambearConfig = Field(default_factory=SambearConfig)
    multistream: MultiStreamConfig = Field(default_factory=MultiStreamConfig)
    extensions: ExtensionsConfig = Field(default_factory=ExtensionsConfig)
    vllm: VLLMConfig = Field(default_factory=VLLMConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    verbose: bool = False

    model_config = SettingsConfigDict(
        env_prefix="LIVEMODELS_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="forbid",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # First source wins: environment overrides values passed in (i.e. YAML).
        return (env_settings, init_settings)

    @model_validator(mode="after")
    def _cross_section_checks(self) -> Config:
        if self.policy.enabled and self.policy.mode == "full" and not self.sambear.checkpoint_path:
            raise ValueError(
                "policy.mode=full requires sambear.checkpoint_path (an untrained policy "
                "makes arbitrary decisions). Use mode=compat to only record decisions."
            )
        if self.training.quantization != "none" and self.model.device in ("mps", "cpu"):
            raise ValueError("training.quantization requires CUDA; set it to 'none' on CPU/MPS")
        return self

    def ensure_directories(self) -> None:
        """Create the local state directories (idempotent)."""
        # data_dir itself is created implicitly as the parent of whichever paths use it.
        for path in (
            self.storage.models_dir,
            self.storage.loras_dir,
            self.storage.conversations_dir,
        ):
            Path(path).mkdir(parents=True, exist_ok=True)

    def experimental_features(self) -> list[str]:
        """Names of enabled experimental features (for startup warnings)."""
        enabled = []
        if self.memory.enabled:
            enabled.append("memory")
        if self.memory_training.enabled:
            enabled.append("memory_training")
        if self.policy.enabled and self.policy.mode != "off":
            enabled.append(f"policy:{self.policy.mode}")
        if self.multistream.enabled:
            enabled.append("multistream")
        return enabled

    def redacted_dict(self) -> dict[str, Any]:
        """Effective config as a dict with secrets masked."""
        data = self.model_dump(mode="json")
        for key in ("api_keys", "admin_api_keys"):
            data["api"][key] = ["***" for _ in data["api"][key]]
        return data


# Old key -> new key (section-qualified). Applied to YAML before validation.
LEGACY_RENAMES: dict[str, str | None] = {
    "training.validation_enabled": "evaluation.enabled",
    "training.validation_sample_size": "evaluation.smoke_sample_size",
    "training.validation_max_new_tokens": "evaluation.smoke_max_new_tokens",
    "training.validation_min_chars": "evaluation.smoke_min_chars",
    "training.validation_max_empty_ratio": "evaluation.smoke_max_empty_ratio",
    "training.validation_max_echo_ratio": "evaluation.smoke_max_echo_ratio",
    "consolidation.validation_sample_size": None,
    "consolidation.validation_max_new_tokens": None,
    "consolidation.validation_min_chars": None,
    "consolidation.validation_max_empty_ratio": None,
    "consolidation.validation_max_echo_ratio": None,
    "consolidation.use_ewc": None,
    "consolidation.ewc_lambda": None,
    "rehearsal": None,
}


def _migrate_legacy(data: dict[str, Any]) -> list[str]:
    """Rewrite legacy keys in-place; return human-readable notes."""
    notes: list[str] = []
    training = data.get("training")
    if isinstance(training, dict):
        q4 = training.pop("load_in_4bit", None)
        q8 = training.pop("load_in_8bit", None)
        if q4 is not None or q8 is not None:
            quant = "4bit" if q4 else "8bit" if q8 else "none"
            training.setdefault("quantization", quant)
            notes.append(f"training.load_in_4bit/8bit -> training.quantization={quant}")
    for old, new in LEGACY_RENAMES.items():
        section, _, key = old.partition(".")
        if not key:
            if section in data:
                data.pop(section)
                notes.append(f"{section} (removed)")
            continue
        block = data.get(section)
        if not isinstance(block, dict) or key not in block:
            continue
        value = block.pop(key)
        if new is None:
            notes.append(f"{old} (removed)")
            continue
        new_section, _, new_key = new.partition(".")
        data.setdefault(new_section, {}).setdefault(new_key, value)
        notes.append(f"{old} -> {new}")
    model = data.get("model")
    if isinstance(model, dict) and model.get("dtype") in ("bf16", "fp16", "fp32"):
        model["dtype"] = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[model["dtype"]]
    return notes


def read_yaml_config(path: str | Path) -> dict[str, Any]:
    import yaml

    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open() as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def load_config(config_path: str | Path | None = None) -> Config:
    """
    Load configuration from an optional YAML file plus environment variables.

    If ``config_path`` is None, ``$LIVEMODELS_CONFIG`` is used, then
    ``./livemodels.yaml`` if it exists.
    """
    path: Path | None = None
    if config_path:
        path = Path(config_path)
    elif os.environ.get("LIVEMODELS_CONFIG"):
        path = Path(os.environ["LIVEMODELS_CONFIG"])
    elif Path("livemodels.yaml").exists():
        path = Path("livemodels.yaml")

    data: dict[str, Any] = {}
    if path is not None:
        data = read_yaml_config(path)
        for note in _migrate_legacy(data):
            log.warning("config %s: legacy key %s", path, note)
    return Config(**data)
