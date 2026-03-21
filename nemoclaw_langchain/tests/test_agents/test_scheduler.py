# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the scheduler agent creation and configuration."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


class TestSchedulerAgent:
    """Verify the scheduler agent is constructed correctly."""

    def test_agent_created_with_correct_tools(self):
        """Agent should be created with all service management and health-check tools."""
        with patch("nemoclaw_langchain.agents.scheduler.create_agent") as mock_create:
            mock_create.return_value = MagicMock()
            mock_llm = MagicMock()

            from nemoclaw_langchain.agents.scheduler import create_scheduler_agent
            create_scheduler_agent(llm=mock_llm)

            mock_create.assert_called_once()
            call_kwargs = mock_create.call_args
            tools = call_kwargs.kwargs.get("tools", call_kwargs[1].get("tools", []))
            tool_names = [t.name for t in tools]

            assert "start_service" in tool_names
            assert "stop_service" in tool_names
            assert "get_service_status" in tool_names
            assert "read_service_logs" in tool_names
            assert "wait_for_sandbox_ready" in tool_names
            assert "wait_for_endpoint_health" in tool_names
            assert "schedule_health_check" in tool_names

    def test_agent_has_system_prompt(self):
        from nemoclaw_langchain.agents.scheduler import SCHEDULER_SYSTEM_PROMPT

        assert "Scheduler Agent" in SCHEDULER_SYSTEM_PROMPT
        assert "telegram-bridge" in SCHEDULER_SYSTEM_PROMPT
        assert "cloudflared" in SCHEDULER_SYSTEM_PROMPT
        assert "health" in SCHEDULER_SYSTEM_PROMPT.lower()

    def test_agent_has_safety_middleware(self):
        """Agent should be created with logging and safety middleware."""
        with patch("nemoclaw_langchain.agents.scheduler.create_agent") as mock_create:
            mock_create.return_value = MagicMock()
            mock_llm = MagicMock()

            from nemoclaw_langchain.agents.scheduler import create_scheduler_agent
            create_scheduler_agent(llm=mock_llm)

            call_kwargs = mock_create.call_args
            middleware = call_kwargs.kwargs.get("middleware", call_kwargs[1].get("middleware", []))
            assert len(middleware) >= 2  # LoggingMiddleware + SafetyMiddleware


class TestOrchestratorSchedulerDelegation:
    """Verify the orchestrator can delegate to the scheduler agent."""

    def test_delegate_to_scheduler_exists(self):
        from nemoclaw_langchain.agents.orchestrator import delegate_to_scheduler
        assert callable(delegate_to_scheduler.invoke)

    def test_orchestrator_has_scheduler_delegation_tool(self):
        """Orchestrator should include delegate_to_scheduler in its tools."""
        with patch("nemoclaw_langchain.agents.orchestrator.create_agent") as mock_create:
            mock_create.return_value = MagicMock()
            mock_llm = MagicMock()

            from nemoclaw_langchain.agents.orchestrator import create_orchestrator_agent
            create_orchestrator_agent(llm=mock_llm)

            call_kwargs = mock_create.call_args
            tools = call_kwargs.kwargs.get("tools", call_kwargs[1].get("tools", []))
            tool_names = [t.name for t in tools]

            assert "delegate_to_scheduler" in tool_names
