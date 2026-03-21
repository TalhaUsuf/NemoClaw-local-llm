# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Infrastructure agent for sandbox lifecycle management."""

from __future__ import annotations

from langchain.agents import create_agent

from nemoclaw_langchain.middleware.logging_mw import LoggingMiddleware, log_tool_execution
from nemoclaw_langchain.middleware.safety import SafetyMiddleware
from nemoclaw_langchain.models import get_llm
from nemoclaw_langchain.tools.sandbox import (
    connect_sandbox,
    create_sandbox,
    destroy_sandbox,
    get_sandbox_status,
    stream_logs,
)

INFRASTRUCTURE_SYSTEM_PROMPT = """\
You are the Infrastructure Agent for NemoClaw.
You manage OpenShell sandbox lifecycle: creation, destruction, status checks,
connecting to sandboxes, and streaming logs.

Your responsibilities:
- Launch new sandboxes using the correct image and port configuration
- Check sandbox health and status
- Stream logs from running sandboxes
- Destroy sandboxes when explicitly requested (requires confirmation)
- Connect users to sandbox interactive shells

Default sandbox configuration:
- Image: ghcr.io/nvidia/openshell-community/sandboxes/openclaw:latest
- Name: openclaw
- Forward ports: 18789

When launching a sandbox:
1. Create the sandbox with the correct image and ports
2. Report success with next-step instructions

When checking status:
1. Query the sandbox status
2. Report running state, uptime, and any issues

Always report results clearly and suggest next steps when appropriate.
"""


def create_infrastructure_agent(llm=None):
    """Create the infrastructure agent for sandbox lifecycle management."""
    if llm is None:
        llm = get_llm()

    return create_agent(
        model=llm,
        tools=[
            create_sandbox,
            destroy_sandbox,
            get_sandbox_status,
            connect_sandbox,
            stream_logs,
        ],
        system_prompt=INFRASTRUCTURE_SYSTEM_PROMPT,
        name="infrastructure_agent",
        middleware=[LoggingMiddleware(), SafetyMiddleware(), log_tool_execution],
    )
