"""DPO CLI paths that don't need a model."""

from pathlib import Path

from click.testing import CliRunner

from livemodels.cli.main import cli


def test_dpo_without_pairs_explains_next_steps(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LIVEMODELS_STORAGE__DATA_DIR", str(tmp_path))
    result = CliRunner().invoke(cli, ["--yes", "train", "dpo", "--dry-run"])
    assert result.exit_code == 1
    assert "prefs sync" in result.output
