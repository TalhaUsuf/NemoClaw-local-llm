# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared test fixtures for NemoClaw LangChain tests."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from nemoclaw_langchain.config import NemoClawOnboardConfig, NemoClawState
from nemoclaw_langchain.state.manager import StateManager


@pytest.fixture
def tmp_state_dir(tmp_path):
    """Provide a temporary state directory."""
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    return state_dir


@pytest.fixture
def tmp_config_path(tmp_path):
    """Provide a temporary config file path."""
    return tmp_path / "config.json"


@pytest.fixture
def state_manager(tmp_state_dir, tmp_config_path):
    """Provide a StateManager using temporary directories."""
    return StateManager(state_dir=tmp_state_dir, config_path=tmp_config_path)


@pytest.fixture
def blank_state():
    """Provide a blank NemoClawState."""
    return NemoClawState(updated_at="2026-03-21T00:00:00+00:00")


@pytest.fixture
def populated_state():
    """Provide a populated NemoClawState with all fields set."""
    return NemoClawState(
        last_run_id="nc-20260321-120000-abc12345",
        last_action="migrate",
        blueprint_version="0.1.0",
        sandbox_name="openclaw",
        migration_snapshot="/root/.nemoclaw/snapshots/pre-migrate-20260321-120000",
        host_backup_path="/root/.nemoclaw/snapshots/pre-migrate-20260321-120000",
        created_at="2026-03-21T00:00:00+00:00",
        updated_at="2026-03-21T12:00:00+00:00",
    )


@pytest.fixture
def sample_onboard_config():
    """Provide a sample onboard configuration."""
    return NemoClawOnboardConfig(
        endpoint_type="build",
        endpoint_url="https://integrate.api.nvidia.com/v1",
        model="nvidia/nemotron-3-super-120b-a12b",
        profile="default",
        credential_env="NVIDIA_API_KEY",
        onboarded_at="2026-03-21T00:00:00+00:00",
    )


@pytest.fixture
def mock_subprocess():
    """Mock subprocess.run for openshell commands."""
    with patch("subprocess.run") as mock:
        mock.return_value = MagicMock(
            returncode=0, stdout="", stderr=""
        )
        yield mock


@pytest.fixture
def mock_subprocess_call():
    """Mock subprocess.call for interactive commands."""
    with patch("subprocess.call") as mock:
        mock.return_value = 0
        yield mock


@pytest.fixture
def mock_openshell_status_running(mock_subprocess):
    """Mock openshell sandbox status returning running state."""
    mock_subprocess.return_value = MagicMock(
        returncode=0,
        stdout=json.dumps({"state": "running", "uptime": "2h 30m"}),
        stderr="",
    )
    return mock_subprocess


@pytest.fixture
def mock_openshell_status_stopped(mock_subprocess):
    """Mock openshell sandbox status returning stopped state."""
    mock_subprocess.return_value = MagicMock(
        returncode=1,
        stdout="",
        stderr="sandbox not found",
    )
    return mock_subprocess


@pytest.fixture
def mock_httpx_client():
    """Mock httpx.Client for API validation calls."""
    with patch("httpx.Client") as mock_cls:
        client = MagicMock()
        mock_cls.return_value.__enter__ = MagicMock(return_value=client)
        mock_cls.return_value.__exit__ = MagicMock(return_value=False)
        yield client


@pytest.fixture
def openclaw_home(tmp_path):
    """Create a temporary ~/.openclaw directory structure."""
    openclaw_dir = tmp_path / ".openclaw"
    openclaw_dir.mkdir()
    (openclaw_dir / "config.json").write_text('{"version": "2026.3.11"}')
    (openclaw_dir / "workspace").mkdir()
    (openclaw_dir / "extensions").mkdir()
    (openclaw_dir / "skills").mkdir()
    return openclaw_dir
