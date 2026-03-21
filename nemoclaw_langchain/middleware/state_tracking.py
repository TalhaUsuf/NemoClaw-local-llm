# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Execution state tracking middleware for audit trails."""

from __future__ import annotations

import logging
import time
from typing import NotRequired

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware

logger = logging.getLogger("nemoclaw.middleware.state_tracking")


class TrackingState(AgentState):
    """Extended agent state with execution tracking fields."""

    model_call_count: NotRequired[int]
    tools_invoked: NotRequired[list[str]]
    start_time: NotRequired[float]


class StateTrackingMiddleware(AgentMiddleware):
    """Track completed operations for audit trail.

    Maintains counters and lists of operations performed
    during an agent invocation.
    """

    state_schema = TrackingState

    def before_model(self, state, runtime):
        # Initialize tracking on first call
        if "start_time" not in state or not state.get("start_time"):
            return {
                "start_time": time.time(),
                "model_call_count": 0,
                "tools_invoked": [],
            }
        return None

    def after_model(self, state, runtime):
        count = state.get("model_call_count", 0) + 1
        logger.debug(f"[tracking] Model call #{count}")

        update: dict = {"model_call_count": count}

        # Track tool calls
        last = state.get("messages", [])[-1] if state.get("messages") else None
        if last and hasattr(last, "tool_calls"):
            tool_calls = getattr(last, "tool_calls", [])
            if tool_calls:
                existing = list(state.get("tools_invoked", []))
                new_tools = [tc.get("name", "?") for tc in tool_calls]
                existing.extend(new_tools)
                update["tools_invoked"] = existing

        return update
