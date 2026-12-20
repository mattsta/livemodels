"""Tests for extension contract CLI commands."""

from __future__ import annotations

import pytest
from click.testing import CliRunner

from livemodels.cli.extensions import extensions
from livemodels.extensions.registry import ExtensionRegistration, get_default_extension_registry


@pytest.fixture(autouse=True)
def _clear_default_registry() -> None:
    registry = get_default_extension_registry()
    registry.clear()
    yield
    registry.clear()


def test_extensions_contracts_command_lists_contracts() -> None:
    runner = CliRunner()
    result = runner.invoke(extensions, ["contracts", "--json"])
    assert result.exit_code == 0
    assert '"name": "inference_engine"' in result.output
    assert "inference_engine" in result.output
    assert "policy_engine" in result.output


def test_extensions_validate_command_succeeds_for_quality_filter() -> None:
    runner = CliRunner()
    result = runner.invoke(
        extensions,
        [
            "validate",
            "--contract",
            "quality_filter",
            "--target",
            "livemodels.training.filters:LengthFilter",
            "--extension-version",
            "1.0",
        ],
    )
    assert result.exit_code == 0
    assert "compatible" in result.output


def test_extensions_validate_command_fails_for_bad_version() -> None:
    runner = CliRunner()
    result = runner.invoke(
        extensions,
        [
            "validate",
            "--contract",
            "quality_filter",
            "--target",
            "livemodels.training.filters:LengthFilter",
            "--extension-version",
            "2.0",
        ],
    )
    assert result.exit_code == 1
    assert "incompatible" in result.output


def test_extensions_register_and_registry_json() -> None:
    runner = CliRunner()
    register_result = runner.invoke(
        extensions,
        [
            "register",
            "--contract",
            "quality_filter",
            "--name",
            "length-filter",
            "--target",
            "livemodels.training.filters:LengthFilter",
            "--version",
            "1.0",
            "--json",
        ],
    )
    assert register_result.exit_code == 0
    assert '"name": "length-filter"' in register_result.output
    assert '"contract_name": "quality_filter"' in register_result.output

    list_result = runner.invoke(
        extensions,
        [
            "registry",
            "--json",
        ],
    )
    assert list_result.exit_code == 0
    assert '"name": "length-filter"' in list_result.output
    assert '"target_ref": "livemodels.training.filters:LengthFilter"' in list_result.output


def test_extensions_discover_command_reports_discovered_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_discover(
        *,
        contract_name: str | None = None,
        overwrite: bool = False,
    ) -> list[ExtensionRegistration]:
        assert contract_name == "quality_filter"
        assert overwrite is False
        return [
            ExtensionRegistration(
                contract_name="quality_filter",
                name="sample",
                target_ref="plugins.filters:SampleFilter",
                version="1.0",
                source="entry_point:livemodels.quality_filter",
            )
        ]

    monkeypatch.setattr("livemodels.cli.extensions.discover_entry_point_extensions", _fake_discover)

    runner = CliRunner()
    result = runner.invoke(
        extensions,
        [
            "discover",
            "--contract",
            "quality_filter",
            "--json",
        ],
    )
    assert result.exit_code == 0
    assert '"name": "sample"' in result.output
    assert '"source": "entry_point:livemodels.quality_filter"' in result.output
