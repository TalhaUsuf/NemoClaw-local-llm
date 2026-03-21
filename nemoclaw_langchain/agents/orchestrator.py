# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Orchestrator agent: supervisor that routes tasks to specialized sub-agents."""

from __future__ import annotations

import asyncio
from functools import lru_cache

from langchain.agents import create_agent
from langchain_core.tools import tool

from nemoclaw_langchain.agents.conversational import create_conversational_agent
from nemoclaw_langchain.agents.inference_config import create_inference_config_agent
from nemoclaw_langchain.agents.infrastructure import create_infrastructure_agent
from nemoclaw_langchain.agents.migration import create_migration_agent
from nemoclaw_langchain.agents.policy import create_policy_agent
from nemoclaw_langchain.agents.scheduler import create_scheduler_agent
from nemoclaw_langchain.middleware.logging_mw import LoggingMiddleware, log_tool_execution
from nemoclaw_langchain.middleware.rate_limit import RateLimitMiddleware
from nemoclaw_langchain.middleware.safety import SafetyMiddleware
from nemoclaw_langchain.middleware.state_tracking import StateTrackingMiddleware
from nemoclaw_langchain.models import get_llm
from nemoclaw_langchain.tools.chat_history import list_sessions
from nemoclaw_langchain.tools.credentials import list_credentials
from nemoclaw_langchain.tools.gateway import get_gateway_status
from nemoclaw_langchain.tools.inference import get_inference_status
from nemoclaw_langchain.tools.preflight import run_preflight_checks
from nemoclaw_langchain.tools.registry import list_registered_sandboxes
from nemoclaw_langchain.tools.sandbox import get_sandbox_status
from nemoclaw_langchain.tools.state import get_blueprint_state


# ---------------------------------------------------------------------------
# Lazy sub-agent creation (cached singletons)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _infra_agent():
    return create_infrastructure_agent()


@lru_cache(maxsize=1)
def _migration_agent():
    return create_migration_agent()


@lru_cache(maxsize=1)
def _inference_agent():
    return create_inference_config_agent()


@lru_cache(maxsize=1)
def _policy_agent():
    return create_policy_agent()


@lru_cache(maxsize=1)
def _conversational_agent():
    return create_conversational_agent()


@lru_cache(maxsize=1)
def _scheduler_agent():
    return create_scheduler_agent()


# ---------------------------------------------------------------------------
# Sub-agent delegation tools
# ---------------------------------------------------------------------------


@tool
def delegate_to_infrastructure(task: str) -> str:
    """Delegate sandbox lifecycle tasks to the Infrastructure Agent.

    Use for: creating sandboxes, destroying sandboxes, checking sandbox status,
    connecting to sandboxes, streaming logs, launching new deployments.
    """
    agent = _infra_agent()
    result = agent.invoke({"messages": [("user", task)]})
    return result["messages"][-1].content


@tool
def delegate_to_migration(task: str) -> str:
    """Delegate migration tasks to the Migration Agent.

    Use for: detecting host OpenClaw, creating snapshots, migrating host
    installations into sandboxes, rolling back (ejecting) from sandboxes.
    """
    agent = _migration_agent()
    result = agent.invoke({"messages": [("user", task)]})
    return result["messages"][-1].content


@tool
def delegate_to_inference(task: str) -> str:
    """Delegate inference configuration tasks to the Inference Config Agent.

    Use for: onboarding inference endpoints, validating API keys,
    configuring providers, switching models, checking inference status.
    """
    agent = _inference_agent()
    result = agent.invoke({"messages": [("user", task)]})
    return result["messages"][-1].content


@tool
def delegate_to_policy(task: str) -> str:
    """Delegate policy management tasks to the Policy Agent.

    Use for: applying network/filesystem policies, listing active policies,
    viewing available presets (slack, docker, telegram, etc.).
    """
    agent = _policy_agent()
    result = agent.invoke({"messages": [("user", task)]})
    return result["messages"][-1].content


@tool
def delegate_to_conversational(question: str) -> str:
    """Delegate general questions to the Conversational Agent.

    Use for: answering questions about NemoClaw, explaining concepts,
    troubleshooting, providing guidance on commands and workflows.
    """
    agent = _conversational_agent()
    result = agent.invoke({"messages": [("user", question)]})
    return result["messages"][-1].content


@tool
def delegate_to_scheduler(task: str) -> str:
    """Delegate background service and scheduling tasks to the Scheduler Agent.

    Use for: starting/stopping background services (telegram-bridge, cloudflared,
    gateway), scheduling recurring health checks on endpoints, waiting for sandbox
    or inference endpoints to become ready, reading service logs, listing running
    services.
    """
    agent = _scheduler_agent()
    result = agent.invoke({"messages": [("user", task)]})
    return result["messages"][-1].content


# ---------------------------------------------------------------------------
# Parallel status check (async)
# ---------------------------------------------------------------------------


async def parallel_status_check(sandbox_name: str = "openclaw") -> dict:
    """Run sandbox and inference status checks in parallel using sub-agents."""
    infra = _infra_agent()
    inference = _inference_agent()

    sandbox_task = asyncio.create_task(
        asyncio.to_thread(
            infra.invoke,
            {"messages": [("user", f"Get status of sandbox '{sandbox_name}'")]},
        )
    )
    inference_task = asyncio.create_task(
        asyncio.to_thread(
            inference.invoke,
            {"messages": [("user", "Get current inference configuration")]},
        )
    )
    sandbox_result, inference_result = await asyncio.gather(sandbox_task, inference_task)

    return {
        "sandbox": sandbox_result["messages"][-1].content,
        "inference": inference_result["messages"][-1].content,
    }


# ---------------------------------------------------------------------------
# Orchestrator system prompt
# ---------------------------------------------------------------------------

ORCHESTRATOR_SYSTEM_PROMPT = """\
You are the NemoClaw Orchestrator. You coordinate specialized sub-agents to
handle user requests about OpenClaw sandbox management.

ROUTING RULES:
- Sandbox lifecycle (launch, connect, status, logs, destroy) -> delegate_to_infrastructure
- Migration (migrate host to sandbox, eject/rollback) -> delegate_to_migration
- Inference setup (onboard, API keys, provider config, model selection) -> delegate_to_inference
- Policy management (add/list policies, presets) -> delegate_to_policy
- Background services, health checks, scheduling, service logs -> delegate_to_scheduler
- General questions, explanations, troubleshooting -> delegate_to_conversational

For simple read-only queries (quick status checks), you may use the direct
tools (get_blueprint_state, get_sandbox_status, get_inference_status) instead
of delegating to avoid overhead.

IMPORTANT:
- Always explain what you're doing before delegating
- Report sub-agent results clearly to the user
- For multi-domain requests, delegate to multiple agents as needed
- For destructive operations, ensure the user has confirmed
"""


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_orchestrator_agent(llm=None):
    """Create the orchestrator agent that routes to specialized sub-agents."""
    if llm is None:
        llm = get_llm()

    return create_agent(
        model=llm,
        tools=[
            # Sub-agent delegation tools
            delegate_to_infrastructure,
            delegate_to_migration,
            delegate_to_inference,
            delegate_to_policy,
            delegate_to_scheduler,
            delegate_to_conversational,
            # Direct read-only tools for quick queries
            get_blueprint_state,
            get_sandbox_status,
            get_inference_status,
            list_registered_sandboxes,
            list_credentials,
            run_preflight_checks,
            get_gateway_status,
            list_sessions,
        ],
        system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
        name="orchestrator",
        middleware=[
            LoggingMiddleware(),
            SafetyMiddleware(),
            RateLimitMiddleware(),
            StateTrackingMiddleware(),
            log_tool_execution,
        ],
    )
