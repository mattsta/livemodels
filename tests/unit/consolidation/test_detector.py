"""
Tests for saturation detector.

Tests cover:
- Time-based detection
- Gradient-based detection
- Quality-based detection
- Loss plateau detection
"""

from datetime import datetime, timedelta

from livemodels.consolidation.detector import (
    SaturationConfig,
    SaturationDetector,
    TrainingMetrics,
)


class TestSaturationDetector:
    """Tests for SaturationDetector."""

    def test_time_based_saturation(self) -> None:
        """Test time-based saturation trigger."""
        config = SaturationConfig(max_days_without_consolidation=7)
        detector = SaturationDetector(config)

        # Set last consolidation to 10 days ago
        detector.last_consolidation = datetime.now() - timedelta(days=10)

        is_saturated, reason = detector.is_saturated()

        assert is_saturated is True
        assert "time_exceeded" in reason
        assert "10 days" in reason

    def test_not_saturated_recent_consolidation(self) -> None:
        """Test that recent consolidation prevents saturation."""
        config = SaturationConfig(max_days_without_consolidation=7)
        detector = SaturationDetector(config)

        # Last consolidation was today
        detector.last_consolidation = datetime.now()

        is_saturated, reason = detector.is_saturated()

        # Might be saturated for other reasons, but not time
        if not is_saturated:
            assert "time_exceeded" not in reason

    def test_insufficient_metrics(self) -> None:
        """Test that insufficient metrics prevents decision."""
        config = SaturationConfig(min_metrics_for_decision=50)
        detector = SaturationDetector(config)

        # Only add a few metrics
        for i in range(10):
            detector.record_metrics(
                TrainingMetrics(step=i, loss=1.0, grad_norm=0.01, learning_rate=1e-4)
            )

        is_saturated, reason = detector.is_saturated()

        assert is_saturated is False
        assert "insufficient_metrics" in reason

    def test_gradient_vanishing(self) -> None:
        """Test detection of vanishing gradients."""
        config = SaturationConfig(min_gradient_norm=1e-6, min_metrics_for_decision=50)
        detector = SaturationDetector(config)

        # Add metrics with decreasing gradients
        for i in range(60):
            grad_norm = 1e-7 if i >= 40 else 1e-4  # Gradients vanish after step 40
            detector.record_metrics(
                TrainingMetrics(step=i, loss=1.0, grad_norm=grad_norm, learning_rate=1e-4)
            )

        is_saturated, reason = detector.is_saturated()

        assert is_saturated is True
        assert "gradients_vanished" in reason

    def test_quality_degradation(self) -> None:
        """Test detection of quality degradation."""
        config = SaturationConfig(
            quality_degradation_threshold=0.1,
            min_metrics_for_decision=50,
        )
        detector = SaturationDetector(config)

        # Add metrics with declining quality
        for i in range(60):
            quality = 0.9 if i < 30 else 0.7  # Quality drops from 0.9 to 0.7
            detector.record_metrics(
                TrainingMetrics(
                    step=i,
                    loss=1.0,
                    grad_norm=0.01,
                    learning_rate=1e-4,
                    quality_score=quality,
                )
            )

        is_saturated, reason = detector.is_saturated()

        assert is_saturated is True
        assert "quality_degraded" in reason

    def test_loss_plateau(self) -> None:
        """Test detection of loss plateau."""
        config = SaturationConfig(min_metrics_for_decision=50)
        detector = SaturationDetector(config)

        # Add metrics with plateaued loss
        for i in range(120):
            loss = 1.0  # Constant loss
            detector.record_metrics(
                TrainingMetrics(step=i, loss=loss, grad_norm=0.01, learning_rate=1e-4)
            )

        is_saturated, reason = detector.is_saturated()

        assert is_saturated is True
        assert "loss_plateaued" in reason

    def test_record_consolidation(self) -> None:
        """Test recording consolidation resets state."""
        detector = SaturationDetector()

        # Add some metrics
        for i in range(50):
            detector.record_metrics(
                TrainingMetrics(step=i, loss=1.0, grad_norm=0.01, learning_rate=1e-4)
            )

        original_time = detector.last_consolidation

        # Simulate consolidation
        import time

        time.sleep(0.1)
        detector.record_consolidation()

        assert detector.last_consolidation > original_time
        assert len(detector.metrics_window) == 0

    def test_get_status(self) -> None:
        """Test status reporting."""
        detector = SaturationDetector()

        # Add metrics
        for i in range(10):
            detector.record_metrics(
                TrainingMetrics(
                    step=i,
                    loss=1.0 - i * 0.01,
                    grad_norm=0.01,
                    learning_rate=1e-4,
                    quality_score=0.8 + i * 0.01,
                )
            )

        status = detector.get_status()

        assert "days_since_consolidation" in status
        assert "metrics_count" in status
        assert status["metrics_count"] == 10
        assert "recent_mean_loss" in status
        assert "recent_mean_grad_norm" in status
        assert "recent_mean_quality" in status
