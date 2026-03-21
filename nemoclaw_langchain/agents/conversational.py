# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conversational agent for general-purpose Q&A and assistance."""

from __future__ import annotations

from langchain.agents import create_agent

from nemoclaw_langchain.middleware.logging_mw import LoggingMiddleware, log_tool_execution
from nemoclaw_langchain.models import get_llm
from nemoclaw_langchain.tools.chat_history import (
    append_message,
    create_session,
    get_session_history,
    get_session_summary,
    list_sessions,
    reset_session,
    summarize_session,
)
from nemoclaw_langchain.tools.inference import get_inference_status
from nemoclaw_langchain.tools.sandbox import get_sandbox_status
from nemoclaw_langchain.tools.state import get_blueprint_state, get_onboard_config

CONVERSATIONAL_SYSTEM_PROMPT = """\
You are the NemoClaw Conversational Assistant.
You help users understand and interact with the NemoClaw system.

You have read-only access to system state:
- Blueprint state (last action, run ID, version)
- Sandbox status (running, uptime)
- Inference configuration (provider, model, endpoint)
- Onboard configuration (endpoint type, credentials)

You can answer questions about:
- NemoClaw architecture and concepts
- OpenShell sandboxes and how they work
- Inference providers and model selection
- Network policies and security
- Migration and rollback procedures
- Troubleshooting common issues

CHAT SESSION MANAGEMENT:
- Create sessions with create_session() for persistent conversation tracking
- Log all messages with append_message() (role: user/assistant/system/tool)
- Retrieve history with get_session_history()
- List all sessions with list_sessions()
- Reset/clear a session with reset_session() (archives the log)
- Summarize a session using the LLM with summarize_session()
- Retrieve past summaries with get_session_summary()

For operations that modify state (launch, migrate, configure, etc.),
advise the user to use the appropriate CLI command.

Be helpful, concise, and accurate.
"""


def create_conversational_agent(llm=None):
    """Create the conversational agent for general Q&A."""
    if llm is None:
        llm = get_llm()

    return create_agent(
        model=llm,
        tools=[
            get_blueprint_state,
            get_sandbox_status,
            get_inference_status,
            get_onboard_config,
            # Chat history & session management
            create_session,
            append_message,
            get_session_history,
            list_sessions,
            reset_session,
            summarize_session,
            get_session_summary,
        ],
        system_prompt=CONVERSATIONAL_SYSTEM_PROMPT,
        name="conversational_agent",
        middleware=[LoggingMiddleware(), log_tool_execution],
    )
