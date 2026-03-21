# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the orchestrator agent routing logic."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest


class TestDelegationTools:
    """Test that delegation tools correctly invoke sub-agents."""

    def test_delegate_to_infrastructure(self):
        """Infrastructure delegation should invoke infrastructure agent."""
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": [MagicMock(content="Sandbox created successfully.")]
        }

        with patch(
            "nemoclaw_langchain.agents.orchestrator._infra_agent",
            return_value=mock_agent,
        ):
            from nemoclaw_langchain.agents.orchestrator import delegate_to_infrastructure

            result = delegate_to_infrastructure.invoke({"task": "Create a new sandbox"})
            assert "sandbox created" in result.lower()
            mock_agent.invoke.assert_called_once()

    def test_delegate_to_migration(self):
        """Migration delegation should invoke migration agent."""
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": [MagicMock(content="Migration completed.")]
        }

        with patch(
            "nemoclaw_langchain.agents.orchestrator._migration_agent",
            return_value=mock_agent,
        ):
            from nemoclaw_langchain.agents.orchestrator import delegate_to_migration

            result = delegate_to_migration.invoke({"task": "Migrate host OpenClaw"})
            assert "migration" in result.lower()

    def test_delegate_to_inference(self):
        """Inference delegation should invoke inference config agent."""
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": [MagicMock(content="Inference configured.")]
        }

        with patch(
            "nemoclaw_langchain.agents.orchestrator._inference_agent",
            return_value=mock_agent,
        ):
            from nemoclaw_langchain.agents.orchestrator import delegate_to_inference

            result = delegate_to_inference.invoke({"task": "Onboard inference"})
            assert "inference" in result.lower()

    def test_delegate_to_policy(self):
        """Policy delegation should invoke policy agent."""
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": [MagicMock(content="Policy applied.")]
        }

        with patch(
            "nemoclaw_langchain.agents.orchestrator._policy_agent",
            return_value=mock_agent,
        ):
            from nemoclaw_langchain.agents.orchestrator import delegate_to_policy

            result = delegate_to_policy.invoke({"task": "Add slack policy"})
            assert "policy" in result.lower()

    def test_delegate_to_conversational(self):
        """Conversational delegation should invoke conversational agent."""
        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": [MagicMock(content="NemoClaw is a sandbox orchestration system.")]
        }

        with patch(
            "nemoclaw_langchain.agents.orchestrator._conversational_agent",
            return_value=mock_agent,
        ):
            from nemoclaw_langchain.agents.orchestrator import delegate_to_conversational

            result = delegate_to_conversational.invoke({"question": "What is NemoClaw?"})
            assert "nemoclaw" in result.lower()
