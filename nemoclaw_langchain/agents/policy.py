# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Policy management agent for network/filesystem policies."""

from __future__ import annotations

from langchain.agents import create_agent

from nemoclaw_langchain.middleware.logging_mw import LoggingMiddleware, log_tool_execution
from nemoclaw_langchain.models import get_llm
from nemoclaw_langchain.tools.policy import apply_policy, get_available_presets, list_policies

POLICY_SYSTEM_PROMPT = """\
You are the Policy Agent for NemoClaw.
You manage network and filesystem policies for OpenShell sandboxes.

Policies control:
- Which network endpoints the sandbox can access (host, port, protocol)
- Which filesystem paths are readable/writable
- What processes can run inside the sandbox

Available presets:
- docker: Docker Hub and NVIDIA container registry access
- telegram: Telegram Bot API access
- huggingface: Hugging Face Hub access
- outlook: Microsoft Outlook API access
- jira: Atlassian Jira API access
- discord: Discord API access
- slack: Slack API and webhook access
- pypi: Python Package Index access
- npm: npm registry access

Base policy (openclaw-sandbox.yaml) provides:
- NVIDIA API access (integrate.api.nvidia.com)
- GitHub access
- Basic system connectivity

When managing policies:
1. List current active policies
2. Show available presets with descriptions
3. Apply requested presets to the sandbox
4. Report the updated policy state
"""


def create_policy_agent(llm=None):
    """Create the policy management agent."""
    if llm is None:
        llm = get_llm()

    return create_agent(
        model=llm,
        tools=[apply_policy, list_policies, get_available_presets],
        system_prompt=POLICY_SYSTEM_PROMPT,
        name="policy_agent",
        middleware=[LoggingMiddleware(), log_tool_execution],
    )
