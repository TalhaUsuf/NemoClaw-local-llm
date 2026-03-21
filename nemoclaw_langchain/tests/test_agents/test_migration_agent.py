# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for migration agent configuration."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from nemoclaw_langchain.agents.migration import (
    MIGRATION_SYSTEM_PROMPT,
    create_migration_agent,
)


class TestMigrationAgent:
    """Tests for migration agent creation and configuration."""

    def test_agent_created_with_correct_tools(self):
        """Agent should be created with all migration tools."""
        with patch("nemoclaw_langchain.agents.migration.create_agent") as mock_create:
            mock_create.return_value = MagicMock()
            mock_llm = MagicMock()

            create_migration_agent(llm=mock_llm)

            call_kwargs = mock_create.call_args
            tools = call_kwargs.kwargs.get("tools", call_kwargs[1].get("tools", []))
            tool_names = [t.name for t in tools]

            assert "detect_host_openclaw" in tool_names
            assert "create_migration_snapshot" in tool_names
            assert "apply_migration" in tool_names
            assert "rollback_migration" in tool_names
            assert "get_blueprint_state" in tool_names
            assert "save_blueprint_state" in tool_names

    def test_agent_has_migration_prompt(self):
        """Agent should have prompts about migration and eject workflows."""
        assert "Migration Agent" in MIGRATION_SYSTEM_PROMPT
        assert "migrate" in MIGRATION_SYSTEM_PROMPT.lower() or "migration" in MIGRATION_SYSTEM_PROMPT.lower()
        assert "rollback" in MIGRATION_SYSTEM_PROMPT.lower() or "eject" in MIGRATION_SYSTEM_PROMPT.lower()

    def test_agent_has_safety_middleware(self):
        """Agent should have safety middleware for destructive operations."""
        with patch("nemoclaw_langchain.agents.migration.create_agent") as mock_create:
            mock_create.return_value = MagicMock()
            mock_llm = MagicMock()

            create_migration_agent(llm=mock_llm)

            call_kwargs = mock_create.call_args
            middleware = call_kwargs.kwargs.get("middleware", call_kwargs[1].get("middleware", []))
            middleware_types = [type(m).__name__ for m in middleware if hasattr(m, '__class__')]
            assert any("Safety" in t for t in middleware_types)
