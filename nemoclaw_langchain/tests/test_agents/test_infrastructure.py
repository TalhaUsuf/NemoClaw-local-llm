# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for infrastructure agent configuration."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from nemoclaw_langchain.agents.infrastructure import (
    INFRASTRUCTURE_SYSTEM_PROMPT,
    create_infrastructure_agent,
)


class TestInfrastructureAgent:
    """Tests for infrastructure agent creation and configuration."""

    def test_agent_created_with_correct_tools(self):
        """Agent should be created with all sandbox lifecycle tools."""
        with patch("nemoclaw_langchain.agents.infrastructure.create_agent") as mock_create:
            mock_create.return_value = MagicMock()
            mock_llm = MagicMock()

            agent = create_infrastructure_agent(llm=mock_llm)

            mock_create.assert_called_once()
            call_kwargs = mock_create.call_args
            tools = call_kwargs.kwargs.get("tools", call_kwargs[1].get("tools", []))
            tool_names = [t.name for t in tools]

            assert "create_sandbox" in tool_names
            assert "destroy_sandbox" in tool_names
            assert "get_sandbox_status" in tool_names
            assert "connect_sandbox" in tool_names
            assert "stream_logs" in tool_names

    def test_agent_has_system_prompt(self):
        """Agent should have a system prompt about sandbox management."""
        assert "Infrastructure Agent" in INFRASTRUCTURE_SYSTEM_PROMPT
        assert "sandbox" in INFRASTRUCTURE_SYSTEM_PROMPT.lower()

    def test_agent_has_middleware(self):
        """Agent should be created with logging and safety middleware."""
        with patch("nemoclaw_langchain.agents.infrastructure.create_agent") as mock_create:
            mock_create.return_value = MagicMock()
            mock_llm = MagicMock()

            create_infrastructure_agent(llm=mock_llm)

            call_kwargs = mock_create.call_args
            middleware = call_kwargs.kwargs.get("middleware", call_kwargs[1].get("middleware", []))
            assert len(middleware) >= 2  # LoggingMiddleware + SafetyMiddleware
