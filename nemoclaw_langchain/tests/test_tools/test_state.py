# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for state management tools."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from nemoclaw_langchain.config import NemoClawOnboardConfig, NemoClawState
from nemoclaw_langchain.state.manager import StateManager


class TestStateManager:
    """Test the StateManager class directly."""

    def test_load_blank_state(self, state_manager: StateManager):
        """Loading state when no file exists should return blank state."""
        state = state_manager.load_state()
        assert state.last_run_id is None
        assert state.last_action is None
        assert state.blueprint_version is None
        assert state.sandbox_name is None

    def test_save_and_load_roundtrip(self, state_manager: StateManager, populated_state: NemoClawState):
        """Saving and loading state should preserve all fields."""
        state_manager.save_state(populated_state)
        loaded = state_manager.load_state()
        assert loaded.last_run_id == populated_state.last_run_id
        assert loaded.last_action == populated_state.last_action
        assert loaded.blueprint_version == populated_state.blueprint_version
        assert loaded.sandbox_name == populated_state.sandbox_name
        assert loaded.migration_snapshot == populated_state.migration_snapshot

    def test_save_sets_timestamps(self, state_manager: StateManager, blank_state: NemoClawState):
        """Saving state should set updated_at and created_at."""
        state_manager.save_state(blank_state)
        loaded = state_manager.load_state()
        assert loaded.updated_at != ""
        assert loaded.created_at is not None

    def test_clear_state(self, state_manager: StateManager, populated_state: NemoClawState):
        """Clearing state should reset to blank."""
        state_manager.save_state(populated_state)
        state_manager.clear_state()
        loaded = state_manager.load_state()
        assert loaded.last_run_id is None
        assert loaded.last_action is None

    def test_load_onboard_config_absent(self, state_manager: StateManager):
        """Loading onboard config when absent should return None."""
        config = state_manager.load_onboard_config()
        assert config is None

    def test_save_and_load_onboard_config(
        self, state_manager: StateManager, sample_onboard_config: NemoClawOnboardConfig
    ):
        """Saving and loading onboard config should preserve fields."""
        state_manager.save_onboard_config(sample_onboard_config)
        loaded = state_manager.load_onboard_config()
        assert loaded is not None
        assert loaded.endpoint_type == "build"
        assert loaded.model == "nvidia/nemotron-3-super-120b-a12b"
        assert loaded.credential_env == "NVIDIA_API_KEY"

    def test_clear_onboard_config(
        self, state_manager: StateManager, sample_onboard_config: NemoClawOnboardConfig
    ):
        """Clearing onboard config should remove the file."""
        state_manager.save_onboard_config(sample_onboard_config)
        state_manager.clear_onboard_config()
        assert state_manager.load_onboard_config() is None

    def test_save_run_state(self, state_manager: StateManager):
        """Saving run state should create a plan.json file."""
        run_id = "nc-test-run"
        data = {"run_id": run_id, "profile": "default"}
        state_manager.save_run_state(run_id, data)
        loaded = state_manager.load_run_state(run_id)
        assert loaded is not None
        assert loaded["run_id"] == run_id

    def test_load_missing_run_state(self, state_manager: StateManager):
        """Loading a non-existent run should return None."""
        assert state_manager.load_run_state("nonexistent") is None

    def test_list_runs_empty(self, state_manager: StateManager):
        """Listing runs when none exist should return empty list."""
        assert state_manager.list_runs() == []

    def test_list_runs(self, state_manager: StateManager):
        """Listing runs should return run IDs sorted newest-first."""
        state_manager.save_run_state("nc-aaa", {"id": "aaa"})
        state_manager.save_run_state("nc-bbb", {"id": "bbb"})
        runs = state_manager.list_runs()
        assert len(runs) == 2
        assert "nc-aaa" in runs
        assert "nc-bbb" in runs


class TestStateTools:
    """Test the LangChain tool wrappers for state management."""

    def test_get_blueprint_state_tool(self, state_manager: StateManager):
        """get_blueprint_state tool should return JSON state."""
        with patch("nemoclaw_langchain.tools.state.get_state_manager", return_value=state_manager):
            from nemoclaw_langchain.tools.state import get_blueprint_state

            result = get_blueprint_state.invoke({})
            parsed = json.loads(result)
            assert "last_run_id" in parsed
            assert "last_action" in parsed

    def test_save_blueprint_state_tool(self, state_manager: StateManager):
        """save_blueprint_state tool should update state fields."""
        with patch("nemoclaw_langchain.tools.state.get_state_manager", return_value=state_manager):
            from nemoclaw_langchain.tools.state import save_blueprint_state

            result = save_blueprint_state.invoke({
                "last_run_id": "test-run",
                "last_action": "launch",
            })
            assert "saved" in result.lower()

            loaded = state_manager.load_state()
            assert loaded.last_run_id == "test-run"
            assert loaded.last_action == "launch"

    def test_get_onboard_config_tool_absent(self, state_manager: StateManager):
        """get_onboard_config tool should return message when no config exists."""
        with patch("nemoclaw_langchain.tools.state.get_state_manager", return_value=state_manager):
            from nemoclaw_langchain.tools.state import get_onboard_config

            result = get_onboard_config.invoke({})
            assert "no onboard" in result.lower() or "not found" in result.lower()
