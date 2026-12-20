"""
Shared pytest fixtures for all tests.

Provides common test utilities and fixtures used across the test suite.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


@pytest.fixture
def temp_dir():
    """Provide a temporary directory that cleans up after test."""
    with TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def test_config():
    """Provide a test configuration with safe defaults."""
    from livemodels.config import Config, StorageConfig

    config = Config()
    config.storage = StorageConfig(
        db_url="sqlite+aiosqlite:///:memory:",
        models_dir=Path("/tmp/livemodels-test/models"),
        loras_dir=Path("/tmp/livemodels-test/loras"),
    )
    return config
