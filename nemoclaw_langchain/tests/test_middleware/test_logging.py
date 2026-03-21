# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for logging middleware."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pytest

from nemoclaw_langchain.middleware.logging_mw import LoggingMiddleware


class TestLoggingMiddleware:
    """Tests for the LoggingMiddleware class."""

    def setup_method(self):
        self.middleware = LoggingMiddleware()

    def test_before_model_logs_message_count(self, caplog):
        """Should log message count before model call."""
        state = {"messages": [MagicMock(), MagicMock(), MagicMock()]}
        with caplog.at_level(logging.INFO, logger="nemoclaw.middleware.logging"):
            result = self.middleware.before_model(state, None)
            assert result is None
            assert any("3 messages" in r.message for r in caplog.records)

    def test_after_model_logs_tool_calls(self, caplog):
        """Should log tool call names after model response."""
        last_msg = MagicMock()
        last_msg.tool_calls = [
            {"name": "create_sandbox"},
            {"name": "get_sandbox_status"},
        ]
        state = {"messages": [last_msg]}
        with caplog.at_level(logging.INFO, logger="nemoclaw.middleware.logging"):
            result = self.middleware.after_model(state, None)
            assert result is None
            assert any("create_sandbox" in r.message for r in caplog.records)

    def test_after_model_logs_response_content(self, caplog):
        """Should log response preview when no tool calls."""
        last_msg = MagicMock(spec=["content"])
        last_msg.content = "Hello, I'm the NemoClaw assistant."
        state = {"messages": [last_msg]}
        with caplog.at_level(logging.INFO, logger="nemoclaw.middleware.logging"):
            result = self.middleware.after_model(state, None)
            assert result is None
            assert any("Hello" in r.message for r in caplog.records)

    def test_after_model_empty_messages(self):
        """Should handle empty messages gracefully."""
        state = {"messages": []}
        result = self.middleware.after_model(state, None)
        assert result is None
