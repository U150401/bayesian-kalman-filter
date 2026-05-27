"""Pytest configuration and fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture
def sample_data() -> dict:
    """Provide sample test data."""
    return {"key": "value", "number": 42}
