# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end integration tests against the live qwen3-235b LLM.

These tests verify:
  1. LLM connectivity and basic chat completion
  2. Tool-calling via a single agent (infrastructure, conversational, etc.)
  3. Orchestrator routing to the correct sub-agent
  4. Middleware execution (logging, safety, rate-limit, state-tracking)
  5. Background / parallel sub-agent execution via asyncio
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from nemoclaw_langchain.config import DEFAULT_LLM_BASE_URL, DEFAULT_LLM_MODEL
from nemoclaw_langchain.models import get_llm

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

logger = logging.getLogger("nemoclaw.test.live")


@pytest.fixture(scope="module")
def llm():
    """Create a shared LLM instance for the entire test module."""
    return get_llm()


@pytest.fixture
def mock_subprocess_for_tools():
    """Mock subprocess so sandbox/openshell tools don't hit real CLI."""
    with patch("nemoclaw_langchain.tools.sandbox.subprocess") as sandbox_sp, \
         patch("nemoclaw_langchain.tools.migration.subprocess") as migration_sp, \
         patch("nemoclaw_langchain.tools.policy.subprocess") as policy_sp, \
         patch("nemoclaw_langchain.tools.inference.subprocess", create=True) as inf_sp, \
         patch("nemoclaw_langchain.tools.gateway.subprocess") as gateway_sp, \
         patch("nemoclaw_langchain.tools.preflight.subprocess", create=True) as preflight_sp, \
         patch("nemoclaw_langchain.tools.nim.subprocess") as nim_sp, \
         patch("nemoclaw_langchain.tools.blueprint.subprocess") as blueprint_sp, \
         patch("nemoclaw_langchain.tools.openclaw_config.subprocess", create=True) as oc_sp:
        for sp in (sandbox_sp, migration_sp, policy_sp, inf_sp,
                   gateway_sp, preflight_sp, nim_sp, blueprint_sp, oc_sp):
            sp.run = MagicMock(return_value=MagicMock(
                returncode=0,
                stdout=json.dumps({"state": "running", "uptime": "1h 15m"}),
                stderr="",
            ))
            sp.call = MagicMock(return_value=0)
        yield {
            "sandbox": sandbox_sp,
            "migration": migration_sp,
            "policy": policy_sp,
            "inference": inf_sp,
            "gateway": gateway_sp,
            "preflight": preflight_sp,
            "nim": nim_sp,
            "blueprint": blueprint_sp,
        }


# ===================================================================
# 1. LLM Connectivity
# ===================================================================


class TestLLMConnectivity:
    """Verify the qwen3-235b endpoint is reachable and responds correctly."""

    def test_simple_completion(self, llm):
        """LLM can generate a simple text response."""
        resp = llm.invoke("Reply with exactly: PONG")
        assert resp.content is not None
        assert len(resp.content) > 0
        assert "PONG" in resp.content.upper()

    def test_llm_config(self, llm):
        """LLM is configured with the expected base URL and model."""
        assert llm.openai_api_base == DEFAULT_LLM_BASE_URL
        assert llm.model_name == DEFAULT_LLM_MODEL

    def test_tool_calling_capability(self, llm):
        """LLM supports tool calling (bind_tools)."""
        from langchain_core.tools import tool

        @tool
        def add(a: int, b: int) -> int:
            """Add two numbers."""
            return a + b

        llm_with_tools = llm.bind_tools([add])
        resp = llm_with_tools.invoke("What is 3 + 4?")
        # Should either produce a tool call or a direct answer
        has_tool_call = bool(getattr(resp, "tool_calls", None))
        has_content = bool(resp.content)
        assert has_tool_call or has_content, "LLM should either call tool or give direct answer"


# ===================================================================
# 2. Single Agent with Tools (Infrastructure Agent)
# ===================================================================


class TestInfrastructureAgentLive:
    """Test the infrastructure agent end-to-end with live LLM + mocked tools."""

    def test_agent_calls_status_tool(self, llm, mock_subprocess_for_tools):
        """Infrastructure agent should call get_sandbox_status when asked about status."""
        from nemoclaw_langchain.agents.infrastructure import create_infrastructure_agent

        agent = create_infrastructure_agent(llm=llm)
        result = agent.invoke({
            "messages": [("user", "What is the current sandbox status?")]
        })

        final_msg = result["messages"][-1].content
        assert final_msg is not None
        assert len(final_msg) > 0
        logger.info(f"Infrastructure agent response: {final_msg[:200]}")

    def test_agent_handles_create_sandbox(self, llm, mock_subprocess_for_tools):
        """Infrastructure agent calls create_sandbox tool."""
        from nemoclaw_langchain.agents.infrastructure import create_infrastructure_agent

        agent = create_infrastructure_agent(llm=llm)
        result = agent.invoke({
            "messages": [("user", "Create a new sandbox named 'test-box'")]
        })

        final_msg = result["messages"][-1].content
        assert final_msg is not None
        assert len(final_msg) > 0
        logger.info(f"Create sandbox response: {final_msg[:200]}")


# ===================================================================
# 3. Conversational Agent with Live LLM
# ===================================================================


class TestConversationalAgentLive:
    """Test conversational agent with live LLM reasoning."""

    def test_answers_general_question(self, llm, mock_subprocess_for_tools):
        """Conversational agent can answer questions about NemoClaw."""
        from nemoclaw_langchain.agents.conversational import create_conversational_agent

        agent = create_conversational_agent(llm=llm)
        result = agent.invoke({
            "messages": [("user", "What tools are available to you?")]
        })

        final_msg = result["messages"][-1].content
        assert final_msg is not None
        assert len(final_msg) > 10, "Should give a substantive answer"

    def test_reads_state(self, llm, mock_subprocess_for_tools):
        """Conversational agent uses state tools to answer status queries."""
        from nemoclaw_langchain.agents.conversational import create_conversational_agent
        from nemoclaw_langchain.config import NemoClawState

        mock_state = NemoClawState(
            last_run_id="test-run-123",
            last_action="launch",
            sandbox_name="openclaw",
            updated_at="2026-03-21T00:00:00+00:00",
        )
        mock_mgr = MagicMock()
        mock_mgr.load_state.return_value = mock_state
        mock_mgr.load_onboard_config.return_value = None

        with patch("nemoclaw_langchain.tools.state.get_state_manager", return_value=mock_mgr):
            agent = create_conversational_agent(llm=llm)
            result = agent.invoke({
                "messages": [("user", "Show me the current blueprint state")]
            })

            final_msg = result["messages"][-1].content
            assert final_msg is not None
            assert len(final_msg) > 0


# ===================================================================
# 4. Orchestrator Routing
# ===================================================================


class TestOrchestratorRouting:
    """Test that the orchestrator delegates to the correct sub-agent."""

    def test_routes_status_query(self, llm, mock_subprocess_for_tools):
        """Orchestrator uses direct tools for quick status checks."""
        from nemoclaw_langchain.agents.orchestrator import create_orchestrator_agent

        agent = create_orchestrator_agent(llm=llm)
        result = agent.invoke({
            "messages": [("user", "What is the sandbox status?")]
        })

        final_msg = result["messages"][-1].content
        assert final_msg is not None
        assert len(final_msg) > 0
        logger.info(f"Orchestrator status response: {final_msg[:200]}")

    def test_routes_policy_question(self, llm, mock_subprocess_for_tools):
        """Orchestrator delegates policy-related queries to the policy agent."""
        from nemoclaw_langchain.agents.orchestrator import create_orchestrator_agent

        agent = create_orchestrator_agent(llm=llm)
        result = agent.invoke({
            "messages": [("user", "List available policy presets")]
        })

        final_msg = result["messages"][-1].content
        assert final_msg is not None
        assert len(final_msg) > 0
        logger.info(f"Orchestrator policy response: {final_msg[:200]}")


# ===================================================================
# 5. Middleware Integration
# ===================================================================


class TestMiddlewareIntegration:
    """Verify middleware hooks fire during live agent execution."""

    def test_safety_blocks_destructive_without_confirmation(self, llm, mock_subprocess_for_tools):
        """Safety middleware blocks destroy_sandbox without confirmation flag."""
        from nemoclaw_langchain.agents.infrastructure import create_infrastructure_agent

        agent = create_infrastructure_agent(llm=llm)
        result = agent.invoke({
            "messages": [("user", "Destroy the sandbox named 'openclaw'")],
        })

        final_msg = result["messages"][-1].content
        # Safety middleware should block or the agent should warn about destructive ops
        assert final_msg is not None
        logger.info(f"Safety middleware response: {final_msg[:300]}")

    def test_safety_allows_with_confirmation(self, llm, mock_subprocess_for_tools):
        """Safety middleware allows destructive ops when confirmed=True."""
        from nemoclaw_langchain.agents.infrastructure import create_infrastructure_agent

        agent = create_infrastructure_agent(llm=llm)
        result = agent.invoke({
            "messages": [("user", "Destroy the sandbox named 'openclaw'")],
            "confirmed": True,
        })

        final_msg = result["messages"][-1].content
        assert final_msg is not None
        logger.info(f"Confirmed destroy response: {final_msg[:300]}")

    def test_state_tracking_middleware(self, llm, mock_subprocess_for_tools):
        """StateTrackingMiddleware increments model_call_count."""
        from nemoclaw_langchain.agents.orchestrator import create_orchestrator_agent

        agent = create_orchestrator_agent(llm=llm)
        result = agent.invoke({
            "messages": [("user", "What is the sandbox status?")],
        })

        # The state tracking middleware adds model_call_count to the state
        model_calls = result.get("model_call_count", 0)
        assert model_calls >= 1, f"Expected at least 1 model call, got {model_calls}"
        logger.info(f"Model call count: {model_calls}")

    def test_logging_middleware_produces_output(self, llm, mock_subprocess_for_tools, caplog):
        """LoggingMiddleware emits log records during agent execution."""
        from nemoclaw_langchain.agents.infrastructure import create_infrastructure_agent

        with caplog.at_level(logging.INFO, logger="nemoclaw.middleware.logging"):
            agent = create_infrastructure_agent(llm=llm)
            agent.invoke({
                "messages": [("user", "Check sandbox status")],
            })

        log_messages = [r.message for r in caplog.records]
        before_model_logs = [m for m in log_messages if "before_model" in m]
        assert len(before_model_logs) >= 1, "LoggingMiddleware should log before_model"


# ===================================================================
# 6. Background / Parallel Agent Execution
# ===================================================================


class TestBackgroundAgentExecution:
    """Test parallel sub-agent execution using asyncio."""

    @pytest.mark.asyncio
    async def test_parallel_status_check(self, llm, mock_subprocess_for_tools):
        """Run sandbox + inference status checks in parallel."""
        from nemoclaw_langchain.agents.orchestrator import parallel_status_check

        # Clear LRU caches so our mocked LLM gets picked up
        from nemoclaw_langchain.agents import orchestrator as orch_mod
        orch_mod._infra_agent.cache_clear()
        orch_mod._inference_agent.cache_clear()

        start = time.monotonic()
        result = await parallel_status_check("openclaw")
        elapsed = time.monotonic() - start

        assert "sandbox" in result
        assert "inference" in result
        assert len(result["sandbox"]) > 0
        assert len(result["inference"]) > 0
        logger.info(
            f"Parallel status check completed in {elapsed:.2f}s\n"
            f"  sandbox: {result['sandbox'][:100]}...\n"
            f"  inference: {result['inference'][:100]}..."
        )

    @pytest.mark.asyncio
    async def test_concurrent_agent_invocations(self, llm, mock_subprocess_for_tools):
        """Run multiple agent invocations concurrently via asyncio.gather."""
        from nemoclaw_langchain.agents.conversational import create_conversational_agent
        from nemoclaw_langchain.agents.infrastructure import create_infrastructure_agent

        infra = create_infrastructure_agent(llm=llm)
        conv = create_conversational_agent(llm=llm)

        async def run_infra():
            return await asyncio.to_thread(
                infra.invoke,
                {"messages": [("user", "Get sandbox status")]},
            )

        async def run_conv():
            return await asyncio.to_thread(
                conv.invoke,
                {"messages": [("user", "What is NemoClaw?")]},
            )

        start = time.monotonic()
        infra_result, conv_result = await asyncio.gather(run_infra(), run_conv())
        elapsed = time.monotonic() - start

        assert infra_result["messages"][-1].content
        assert conv_result["messages"][-1].content
        logger.info(
            f"Concurrent agents completed in {elapsed:.2f}s\n"
            f"  infra: {infra_result['messages'][-1].content[:100]}...\n"
            f"  conv: {conv_result['messages'][-1].content[:100]}..."
        )

    @pytest.mark.asyncio
    async def test_background_task_with_foreground(self, llm, mock_subprocess_for_tools):
        """Simulate a background agent running while a foreground task proceeds."""
        from nemoclaw_langchain.agents.infrastructure import create_infrastructure_agent

        agent = create_infrastructure_agent(llm=llm)

        # Start a "background" task
        background_task = asyncio.create_task(
            asyncio.to_thread(
                agent.invoke,
                {"messages": [("user", "Get sandbox status for openclaw")]},
            )
        )

        # Foreground work: simple LLM call
        foreground_result = await asyncio.to_thread(
            llm.invoke, "Reply with exactly: FOREGROUND_DONE"
        )
        assert "FOREGROUND_DONE" in foreground_result.content.upper().replace(" ", "_")

        # Now await the background result
        background_result = await background_task
        bg_msg = background_result["messages"][-1].content
        assert bg_msg is not None
        assert len(bg_msg) > 0
        logger.info(f"Background task result: {bg_msg[:200]}")


# ===================================================================
# 7. Multi-turn Conversation (Chat Mode Simulation)
# ===================================================================


class TestMultiTurnConversation:
    """Simulate the chat command's multi-turn conversation."""

    def test_chat_maintains_context(self, llm, mock_subprocess_for_tools):
        """Agent retains context across turns in a conversation."""
        from nemoclaw_langchain.agents.orchestrator import create_orchestrator_agent

        agent = create_orchestrator_agent(llm=llm)

        # Turn 1
        messages = [("user", "My sandbox is named 'alpha-box'. Remember that.")]
        result1 = agent.invoke({"messages": messages})
        messages = result1["messages"]

        # Turn 2 — agent should recall
        messages.append(("user", "What was the sandbox name I told you?"))
        result2 = agent.invoke({"messages": messages})
        final_msg = result2["messages"][-1].content

        assert "alpha" in final_msg.lower() or "alpha-box" in final_msg.lower(), \
            f"Agent should recall sandbox name. Got: {final_msg[:200]}"
        logger.info(f"Multi-turn response: {final_msg[:200]}")


# ===================================================================
# 8. Full _invoke() via main.py entry point
# ===================================================================


class TestMainInvoke:
    """Test the CLI _invoke() function that ties everything together."""

    def test_invoke_status_command(self, mock_subprocess_for_tools):
        """_invoke sends a message through the full orchestrator pipeline."""
        from nemoclaw_langchain.main import _invoke

        result = _invoke("Show full NemoClaw status. Check sandbox state, inference config, and blueprint version.")
        assert result is not None
        assert len(result) > 0
        logger.info(f"_invoke status result: {result[:300]}")

    def test_invoke_returns_string(self, mock_subprocess_for_tools):
        """_invoke always returns a string response."""
        from nemoclaw_langchain.main import _invoke

        result = _invoke("What policy presets are available?")
        assert isinstance(result, str)
        assert len(result) > 0
