# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration tests for the launch workflow."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from nemoclaw_langchain.state.manager import StateManager


class TestLaunchWorkflow:
    """Integration tests for the complete launch workflow."""

    def test_create_sandbox_and_save_state(self, state_manager: StateManager):
        """Full launch: create sandbox -> configure inference -> save state."""
        with patch("nemoclaw_langchain.tools.sandbox._run_cmd") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

            from nemoclaw_langchain.tools.sandbox import create_sandbox

            # Step 1: Create sandbox
            result = create_sandbox.invoke({
                "name": "openclaw",
                "image": "ghcr.io/nvidia/openshell-community/sandboxes/openclaw:latest",
            })
            assert "created" in result.lower()

        # Step 2: Save state
        from nemoclaw_langchain.config import NemoClawState

        state = NemoClawState(
            last_run_id="nc-test-launch",
            last_action="launch",
            blueprint_version="0.1.0",
            sandbox_name="openclaw",
        )
        state_manager.save_state(state)

        # Step 3: Verify state saved correctly
        loaded = state_manager.load_state()
        assert loaded.last_action == "launch"
        assert loaded.sandbox_name == "openclaw"
        assert loaded.blueprint_version == "0.1.0"

    def test_sandbox_already_exists_reuses(self):
        """Launch when sandbox already exists should reuse it."""
        with patch("nemoclaw_langchain.tools.sandbox._run_cmd") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1, stdout="", stderr="already exists"
            )

            from nemoclaw_langchain.tools.sandbox import create_sandbox

            result = create_sandbox.invoke({"name": "openclaw"})
            assert "already exists" in result
            assert "reusing" in result.lower()


class TestLaunchWithInference:
    """Integration tests for launch with inference configuration."""

    def test_create_sandbox_then_configure_inference(self, state_manager: StateManager):
        """Launch should create sandbox and configure inference provider."""
        with patch("nemoclaw_langchain.tools.sandbox._run_cmd") as mock_sandbox_run:
            mock_sandbox_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

            from nemoclaw_langchain.tools.sandbox import create_sandbox

            sandbox_result = create_sandbox.invoke({"name": "openclaw"})
            assert "created" in sandbox_result.lower()

        with patch("nemoclaw_langchain.tools.inference._run_cmd") as mock_inf_run:
            mock_inf_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

            from nemoclaw_langchain.tools.inference import configure_inference

            inf_result = configure_inference.invoke({
                "provider_name": "nvidia",
                "provider_type": "openai",
                "endpoint": "https://integrate.api.nvidia.com/v1",
                "model": "nvidia/nemotron-3-super-120b-a12b",
            })
            assert "created" in inf_result.lower() or "route set" in inf_result.lower()
