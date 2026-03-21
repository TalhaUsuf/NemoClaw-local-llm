# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Logging middleware for agent action auditing."""

from __future__ import annotations

import logging
import time

from langchain.agents.middleware import AgentMiddleware, wrap_tool_call

logger = logging.getLogger("nemoclaw.middleware.logging")


class LoggingMiddleware(AgentMiddleware):
    """Log all model calls and tool invocations for debugging and audit."""

    def before_model(self, state, runtime):
        msg_count = len(state.get("messages", []))
        logger.info(f"[before_model] {msg_count} messages in context")
        return None

    def after_model(self, state, runtime):
        last = state.get("messages", [])[-1] if state.get("messages") else None
        if last:
            # Log tool calls if present
            tool_calls = getattr(last, "tool_calls", None)
            if tool_calls:
                names = [tc.get("name", "?") for tc in tool_calls]
                logger.info(f"[after_model] Tool calls: {', '.join(names)}")
            else:
                content = getattr(last, "content", "")
                preview = content[:100] if isinstance(content, str) else str(content)[:100]
                logger.info(f"[after_model] Response: {preview}...")
        return None


@wrap_tool_call
def log_tool_execution(request, handler):
    """Log tool execution with timing."""
    tool_name = request.tool_call.get("name", "unknown")
    logger.info(f"[tool_start] {tool_name}")
    start = time.monotonic()
    try:
        result = handler(request)
        elapsed = time.monotonic() - start
        logger.info(f"[tool_done] {tool_name} ({elapsed:.2f}s)")
        return result
    except Exception as e:
        elapsed = time.monotonic() - start
        logger.error(f"[tool_error] {tool_name} ({elapsed:.2f}s): {e}")
        raise
