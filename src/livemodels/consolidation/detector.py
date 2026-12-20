"""
Saturation detection for LoRA adapters.

Detects when a LoRA adapter has accumulated enough knowledge that it should
be consolidated into the base model. Uses multiple signals to make robust
decisions.

Design Principles:
- Multiple Signals: Don't rely on single metric
- Conservative: Prefer false negatives to false positives
- Observable: Clear reasons for saturation decisions
- Testable: Pure logic with mockable time/metrics
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np


@dataclass
class SaturationConfig:
    """
    Configuration for saturation detection.

    Attributes:
        max_days_without_consolidation: Force consolidation after N days
        min_gradient_norm: Gradient below this indicates saturation
        quality_degradation_threshold: Quality drop triggering consolidation
        window_size: Number of recent metrics to analyze
        min_metrics_for_decision: Minimum metrics needed before deciding
    """

    max_days_without_consolidation: int = 7
    min_gradient_norm: float = 1e-6
    quality_degradation_threshold: float = 0.1  # 10% drop
    window_size: int = 100
    min_metrics_for_decision: int = 50


@dataclass
class TrainingMetrics:
    """
    Training metrics for one step.

    Attributes:
        step: Training step number
        loss: Training loss
        grad_norm: Gradient norm
        learning_rate: Current learning rate
        quality_score: Optional quality score
        timestamp: When metric was recorded
    """

    step: int
    loss: float
    grad_norm: float
    learning_rate: float
    quality_score: float | None = None
    timestamp: datetime = field(default_factory=datetime.now)


class SaturationDetector:
    """
    Detects when LoRA adapter needs consolidation.

    Monitors multiple signals:
    1. Time since last consolidation
    2. Gradient magnitude (learning stalled?)
    3. Quality trends (degrading?)
    4. Loss plateau (not improving?)

    Example:
        >>> detector = SaturationDetector()
        >>> detector.record_metrics(metrics)
        >>> is_saturated, reason = detector.is_saturated()
        >>> if is_saturated:
        >>>     trigger_consolidation()
    """

    def __init__(self, config: SaturationConfig | None = None):
        """
        Initialize detector.

        Args:
            config: Saturation detection configuration
        """
        self.config = config or SaturationConfig()
        self.metrics_window: deque[TrainingMetrics] = deque(maxlen=self.config.window_size)
        self.last_consolidation = datetime.now()

    def record_metrics(self, metrics: TrainingMetrics) -> None:
        """
        Record training metrics for analysis.

        Args:
            metrics: Metrics from a training step
        """
        self.metrics_window.append(metrics)

    def is_saturated(self) -> tuple[bool, str]:
        """
        Check if LoRA is saturated and needs consolidation.

        Returns:
            (is_saturated, reason) tuple
        """
        # Signal 1: Time-based (always check)
        days_since = (datetime.now() - self.last_consolidation).days
        if days_since >= self.config.max_days_without_consolidation:
            return True, f"time_exceeded ({days_since} days)"

        # Need enough data for other checks
        if len(self.metrics_window) < self.config.min_metrics_for_decision:
            return False, f"insufficient_metrics ({len(self.metrics_window)})"

        metrics_list = list(self.metrics_window)

        # Signal 2: Gradient magnitude (learning stalled?)
        recent_grads = [m.grad_norm for m in metrics_list[-20:]]
        mean_grad = np.mean(recent_grads)

        if mean_grad < self.config.min_gradient_norm:
            return True, f"gradients_vanished (mean={mean_grad:.2e})"

        # Signal 3: Quality degradation (if quality scores available)
        quality_scores = [m.quality_score for m in metrics_list if m.quality_score is not None]

        if len(quality_scores) >= self.config.min_metrics_for_decision:
            old_quality = np.mean(quality_scores[:20])
            recent_quality = np.mean(quality_scores[-20:])

            if old_quality > 0:
                degradation = (old_quality - recent_quality) / old_quality

                if degradation > self.config.quality_degradation_threshold:
                    return (
                        True,
                        f"quality_degraded ({degradation:.1%} drop)",
                    )

        # Signal 4: Loss plateau (not improving?)
        if self._loss_plateaued(metrics_list):
            return True, "loss_plateaued"

        return False, "not_saturated"

    def _loss_plateaued(
        self,
        metrics_list: list[TrainingMetrics],
        window: int = 100,
        threshold: float = 0.01,
    ) -> bool:
        """
        Check if loss has plateaued.

        Args:
            metrics_list: List of metrics
            window: Window size for plateau detection
            threshold: Minimum improvement rate

        Returns:
            True if plateaued
        """
        if len(metrics_list) < window:
            return False

        recent = metrics_list[-window:]
        losses = [m.loss for m in recent]

        # Check if loss is flat (variance very low)
        if np.std(losses) < threshold:
            return True

        # Check if loss is not improving
        first_half = losses[: window // 2]
        second_half = losses[window // 2 :]

        improvement = np.mean(first_half) - np.mean(second_half)
        improvement_rate = improvement / np.mean(first_half) if np.mean(first_half) > 0 else 0

        return bool(improvement_rate < threshold)

    def record_consolidation(self) -> None:
        """Record that consolidation occurred."""
        self.last_consolidation = datetime.now()
        self.metrics_window.clear()

    def get_status(self) -> dict[str, Any]:
        """
        Get detector status.

        Returns:
            Dict with current state and metrics
        """
        days_since = (datetime.now() - self.last_consolidation).days
        metrics_list = list(self.metrics_window)

        status: dict[str, Any] = {
            "days_since_consolidation": days_since,
            "metrics_count": len(metrics_list),
            "last_consolidation": self.last_consolidation.isoformat(),
        }

        if metrics_list:
            recent = metrics_list[-20:]
            status.update(
                {
                    "recent_mean_loss": np.mean([m.loss for m in recent]),
                    "recent_mean_grad_norm": np.mean([m.grad_norm for m in recent]),
                }
            )

            quality_scores = [m.quality_score for m in recent if m.quality_score is not None]
            if quality_scores:
                status["recent_mean_quality"] = np.mean(quality_scores)

        return status
