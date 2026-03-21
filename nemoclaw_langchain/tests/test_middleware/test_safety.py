# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for safety middleware."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from nemoclaw_langchain.middleware.safety import DESTRUCTIVE_TOOLS, SafetyMiddleware


class TestSafetyMiddleware:
    """Tests for the SafetyMiddleware class."""

    def setup_method(self):
        self.middleware = SafetyMiddleware()

    def test_non_destructive_passes(self):
        """Non-destructive tool calls should pass through."""
        last_msg = MagicMock()
        last_msg.tool_calls = [{"name": "get_sandbox_status"}]
        state = {"messages": [last_msg]}
        result = self.middleware.after_model(state, None)
        assert result is None

    def test_destructive_blocked_without_confirmation(self):
        """Destructive tool calls without confirmation should be blocked."""
        last_msg = MagicMock()
        last_msg.tool_calls = [{"name": "destroy_sandbox"}]
        state = {"messages": [last_msg], "confirmed": False}
        result = self.middleware.after_model(state, None)
        assert result is not None
        assert "jump_to" in result
        assert result["jump_to"] == "end"

    def test_destructive_allowed_with_confirmation(self):
        """Destructive tool calls with confirmation should pass through."""
        last_msg = MagicMock()
        last_msg.tool_calls = [{"name": "destroy_sandbox"}]
        state = {"messages": [last_msg], "confirmed": True}
        result = self.middleware.after_model(state, None)
        assert result is None

    def test_no_tool_calls_passes(self):
        """Messages without tool calls should pass through."""
        last_msg = MagicMock(spec=[])  # No tool_calls attribute
        state = {"messages": [last_msg]}
        result = self.middleware.after_model(state, None)
        assert result is None

    def test_empty_messages_passes(self):
        """Empty message list should pass through."""
        state = {"messages": []}
        result = self.middleware.after_model(state, None)
        assert result is None

    def test_multiple_destructive_tools_blocked(self):
        """Multiple destructive tool calls should all be blocked."""
        last_msg = MagicMock()
        last_msg.tool_calls = [
            {"name": "destroy_sandbox"},
            {"name": "rollback_migration"},
        ]
        state = {"messages": [last_msg]}
        result = self.middleware.after_model(state, None)
        assert result is not None
        assert "SAFETY WARNING" in result["messages"][0].content

    def test_all_destructive_tools_defined(self):
        """All expected destructive tools should be in the set."""
        assert "destroy_sandbox" in DESTRUCTIVE_TOOLS
        assert "rollback_migration" in DESTRUCTIVE_TOOLS
        assert "apply_migration" in DESTRUCTIVE_TOOLS
        assert "clear_nemoclaw_state" in DESTRUCTIVE_TOOLS
