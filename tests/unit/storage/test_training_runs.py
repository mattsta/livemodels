"""
Tests for training run tracking.
"""

from datetime import datetime

from livemodels.storage.training_runs import TrainingRunRepository


async def test_training_run_create_update_list() -> None:
    """Create, update, and list training runs."""
    repo = TrainingRunRepository("sqlite+aiosqlite:///:memory:")
    await repo.initialize()

    try:
        run_id = await repo.create_run(
            run_type="sft",
            base_model_path="model",
            examples_total=10,
        )

        await repo.update_run(
            run_id,
            status="completed",
            output_path="./lora",
            examples_used=8,
            completed_at=datetime.now(),
            metrics={"loss": 1.23},
        )

        runs = await repo.list_runs(limit=5)
        assert len(runs) == 1
        assert runs[0].run_id == run_id
        assert runs[0].run_type == "sft"
        assert runs[0].status == "completed"
        assert runs[0].output_path == "./lora"
        assert runs[0].examples_used == 8
    finally:
        await repo.close()
