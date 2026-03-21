# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Safety middleware to guard destructive operations."""

from __future__ import annotations

import logging

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage

logger = logging.getLogger("nemoclaw.middleware.safety")

# Tools that require explicit confirmation before execution
DESTRUCTIVE_TOOLS = frozenset({
    "destroy_sandbox",
    "rollback_migration",
    "apply_migration",
    "clear_nemoclaw_state",
})


class SafetyMiddleware(AgentMiddleware):
    """Intercept destructive tool calls and require confirmation.

    When the model tries to call a destructive tool, this middleware
    checks if the 'confirmed' flag is set in state. If not, it
    replaces the response with a warning message asking for confirmation.
    """

    def after_model(self, state, runtime):
        last = state.get("messages", [])[-1] if state.get("messages") else None
        if not last or not hasattr(last, "tool_calls"):
            return None

        tool_calls = getattr(last, "tool_calls", [])
        if not tool_calls:
            return None

        # Check if any tool call is destructive
        destructive_calls = [
            tc for tc in tool_calls
            if tc.get("name") in DESTRUCTIVE_TOOLS
        ]

        if not destructive_calls:
            return None

        # Check if confirmed flag is in state
        confirmed = state.get("confirmed", False)
        if confirmed:
            logger.info(
                f"[safety] Allowing destructive operation (confirmed): "
                f"{[tc['name'] for tc in destructive_calls]}"
            )
            return None

        # Block the destructive operation
        tool_names = [tc["name"] for tc in destructive_calls]
        logger.warning(f"[safety] Blocking destructive operations: {tool_names}")

        warning = (
            f"SAFETY WARNING: The following destructive operations were requested: "
            f"{', '.join(tool_names)}. "
            f"These operations cannot be easily reversed. "
            f"Please confirm by using the --confirm flag or explicitly confirming."
        )

        return {
            "messages": [AIMessage(content=warning)],
            "jump_to": "end",
        }
