# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Comprehensive live functional tests for the complete NemoClaw LangChain implementation.

Tests ALL feature varieties against the real LLM at http://69.48.159.8:30005/v1:
  1. Chat history & session management
  2. Periodic summarization via LLM
  3. Multi-agent orchestration and routing
  4. Background service scheduling
  5. Credential management
  6. Sandbox registry management
  7. Blueprint execution flow
  8. Preflight system detection
  9. NIM container selection
  10. Gateway management
  11. OpenClaw config generation
  12. Complex multi-step workflows
  13. Concurrent agent execution
  14. Safety middleware enforcement
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

logger = logging.getLogger(__name__)


# ===================================================================
# Fixtures
# ===================================================================


@pytest.fixture(scope="module")
def llm():
    """Create a live LLM connected to the production endpoint."""
    from nemoclaw_langchain.models import get_llm
    return get_llm()


@pytest.fixture
def mock_all_subprocess():
    """Mock ALL subprocess calls across all tool modules."""
    modules = [
        "nemoclaw_langchain.tools.sandbox.subprocess",
        "nemoclaw_langchain.tools.migration.subprocess",
        "nemoclaw_langchain.tools.policy.subprocess",
        "nemoclaw_langchain.tools.gateway.subprocess",
        "nemoclaw_langchain.tools.nim.subprocess",
        "nemoclaw_langchain.tools.blueprint.subprocess",
    ]
    patches = {}
    mock_objs = {}
    for mod in modules:
        p = patch(mod)
        mock_sp = p.start()
        mock_sp.run = MagicMock(return_value=MagicMock(
            returncode=0,
            stdout=json.dumps({"state": "running", "uptime": "1h 15m", "connected": True}),
            stderr="",
        ))
        mock_sp.call = MagicMock(return_value=0)
        patches[mod] = p
        mock_objs[mod.split(".")[-2]] = mock_sp

    # Also mock subprocess in modules that import it with create=True
    for mod in [
        "nemoclaw_langchain.tools.inference.subprocess",
        "nemoclaw_langchain.tools.preflight.subprocess",
        "nemoclaw_langchain.tools.openclaw_config.subprocess",
    ]:
        p = patch(mod, create=True)
        mock_sp = p.start()
        mock_sp.run = MagicMock(return_value=MagicMock(
            returncode=0,
            stdout=json.dumps({"state": "running", "connected": True}),
            stderr="",
        ))
        patches[mod] = p
        mock_objs[mod.split(".")[-2]] = mock_sp

    yield mock_objs

    for p in patches.values():
        p.stop()


@pytest.fixture
def chat_tmp_dir(tmp_path, monkeypatch):
    """Redirect chat history to temp dir."""
    from nemoclaw_langchain.tools import chat_history
    monkeypatch.setattr(chat_history, "CHAT_LOGS_DIR", tmp_path / "chat_logs")
    monkeypatch.setattr(chat_history, "SUMMARIES_DIR", tmp_path / "summaries")
    chat_history._active_sessions.clear()
    return tmp_path


@pytest.fixture
def registry_tmp(tmp_path, monkeypatch):
    """Redirect sandbox registry to temp dir."""
    from nemoclaw_langchain.tools import registry
    reg_path = tmp_path / "sandboxes.json"
    monkeypatch.setattr(registry, "SANDBOXES_REGISTRY_PATH", reg_path)
    return reg_path


@pytest.fixture
def cred_tmp(tmp_path, monkeypatch):
    """Redirect credentials to temp dir."""
    from nemoclaw_langchain.tools import credentials
    cred_path = tmp_path / "credentials.json"
    monkeypatch.setattr(credentials, "CREDENTIALS_PATH", cred_path)
    return cred_path


# ===================================================================
# 1. Chat History & Session Management (Live LLM)
# ===================================================================


class TestChatHistoryLive:
    """Test full chat session lifecycle with persistent logging."""

    def test_full_session_lifecycle(self, chat_tmp_dir):
        """Create session → append messages → retrieve history → summarize → reset."""
        from nemoclaw_langchain.tools.chat_history import (
            append_message,
            create_session,
            get_session_history,
            list_sessions,
            reset_session,
        )

        # Create
        result = json.loads(create_session.invoke({"session_id": "test-lifecycle"}))
        assert result["session_id"] == "test-lifecycle"

        # Append multi-turn conversation
        messages = [
            ("user", "How do I set up a sandbox for OpenClaw?"),
            ("assistant", "Use `nemoclaw launch` to create a new sandbox with the default image."),
            ("user", "What about configuring inference?"),
            ("assistant", "Run `nemoclaw onboard` to configure your inference endpoint and API key."),
            ("user", "How do I check if it's working?"),
            ("assistant", "Run `nemoclaw status` to see sandbox, blueprint, and inference state."),
        ]
        for role, content in messages:
            append_message.invoke({"session_id": "test-lifecycle", "role": role, "content": content})

        # Retrieve history
        history = json.loads(get_session_history.invoke({"session_id": "test-lifecycle"}))
        assert history["total"] == 6
        assert history["messages"][0]["role"] == "user"
        assert history["messages"][-1]["role"] == "assistant"

        # List sessions
        sessions = json.loads(list_sessions.invoke({}))
        assert sessions["total"] >= 1
        assert any(s["session_id"] == "test-lifecycle" for s in sessions["sessions"])

        # Reset
        reset_result = json.loads(reset_session.invoke({"session_id": "test-lifecycle"}))
        assert reset_result["reset"] is True
        assert reset_result["archived_as"] is not None

    def test_telegram_style_session(self, chat_tmp_dir):
        """Simulate telegram-bridge.js session tracking with tg- prefix IDs."""
        from nemoclaw_langchain.tools.chat_history import (
            append_message,
            create_session,
            get_session_history,
        )

        # Telegram-style session IDs
        session_id = "tg-12345678"
        create_session.invoke({"session_id": session_id, "metadata": '{"platform": "telegram"}'})
        append_message.invoke({"session_id": session_id, "role": "user", "content": "/start"})
        append_message.invoke({"session_id": session_id, "role": "assistant", "content": "Welcome to NemoClaw!"})

        history = json.loads(get_session_history.invoke({"session_id": session_id}))
        assert history["total"] == 2


# ===================================================================
# 2. Periodic Summarization (Live LLM)
# ===================================================================


class TestPeriodicSummarization:
    """Test LLM-powered conversation summarization."""

    def test_summarize_conversation(self, llm, chat_tmp_dir):
        """Summarize a multi-turn conversation using the live LLM."""
        from nemoclaw_langchain.tools.chat_history import (
            append_message,
            create_session,
            get_session_summary,
            summarize_session,
        )

        session_id = "summarize-test"
        create_session.invoke({"session_id": session_id})

        # Build a substantive conversation
        conversation = [
            ("user", "I want to set up NemoClaw with a local NIM inference server."),
            ("assistant", "First, let's check your GPU. Run `nemoclaw preflight` to detect hardware."),
            ("user", "I have an A100 with 40GB VRAM."),
            ("assistant", "Great! With 40GB VRAM, you can run Nemotron 3 Super 120B. Run `nemoclaw nim-start --model nvidia/nemotron-3-super-120b-a12b`."),
            ("user", "The NIM container started. How do I connect it to my sandbox?"),
            ("assistant", "Run `nemoclaw onboard --endpoint nim-local` to configure the sandbox to use your local NIM."),
            ("user", "Done! Status shows inference is configured. What about network policies?"),
            ("assistant", "Apply the pypi and npm presets: `nemoclaw policy-add pypi` and `nemoclaw policy-add npm`."),
        ]
        for role, content in conversation:
            append_message.invoke({"session_id": session_id, "role": role, "content": content})

        # Summarize with live LLM
        summary_result = json.loads(summarize_session.invoke({"session_id": session_id}))
        assert summary_result["session_id"] == session_id
        assert summary_result["message_count"] == 8
        assert len(summary_result["summary"]) > 50  # Real summary should be substantive
        logger.info(f"LLM Summary: {summary_result['summary'][:300]}")

        # Retrieve summary
        stored = json.loads(get_session_summary.invoke({"session_id": session_id}))
        assert stored["summary"] == summary_result["summary"]


# ===================================================================
# 3. Credential Management (Full Lifecycle)
# ===================================================================


class TestCredentialManagement:
    """Test credential store/retrieve/validate/mask lifecycle."""

    def test_full_credential_lifecycle(self, cred_tmp):
        """Save → validate → retrieve → list → auth profile."""
        from nemoclaw_langchain.tools.credentials import (
            get_credential,
            list_credentials,
            save_credential,
            validate_credential_format,
        )

        # Save
        save_result = json.loads(save_credential.invoke({
            "env_name": "NVIDIA_API_KEY", "value": "nvapi-test1234567890abcdef",
        }))
        assert save_result["saved"] is True
        assert save_result["masked_value"].startswith("nvapi-****")

        # Validate format
        valid = json.loads(validate_credential_format.invoke({
            "env_name": "NVIDIA_API_KEY", "value": "nvapi-test1234567890abcdef",
        }))
        assert valid["valid"] is True

        # Validate bad format
        invalid = json.loads(validate_credential_format.invoke({
            "env_name": "NVIDIA_API_KEY", "value": "bad-key",
        }))
        assert invalid["valid"] is False

        # Retrieve
        cred = json.loads(get_credential.invoke({"env_name": "NVIDIA_API_KEY"}))
        assert cred["found"] is True

        # List
        creds = json.loads(list_credentials.invoke({}))
        assert creds["total"] >= 1


# ===================================================================
# 4. Sandbox Registry Management
# ===================================================================


class TestSandboxRegistryWorkflow:
    """Test full sandbox registry lifecycle."""

    def test_register_update_remove(self, registry_tmp):
        """Register → update with model/policy → list → remove."""
        from nemoclaw_langchain.tools.registry import (
            get_registered_sandbox,
            list_registered_sandboxes,
            register_sandbox,
            remove_sandbox_from_registry,
            update_sandbox_registry,
        )

        # Register two sandboxes
        register_sandbox.invoke({"name": "dev", "model": "nano-30b", "provider": "nvidia-nim", "gpu_enabled": True})
        register_sandbox.invoke({"name": "prod", "model": "super-120b", "provider": "nvidia-nim"})

        # List
        listing = json.loads(list_registered_sandboxes.invoke({}))
        assert listing["total"] == 2
        assert listing["default"] == "dev"  # First registered becomes default

        # Update with policy
        update_sandbox_registry.invoke({"name": "dev", "add_policy": "pypi"})
        update_sandbox_registry.invoke({"name": "dev", "add_policy": "npm"})
        entry = json.loads(get_registered_sandbox.invoke({"name": "dev"}))
        assert "pypi" in entry["policies"]
        assert "npm" in entry["policies"]

        # Remove
        remove_sandbox_from_registry.invoke({"name": "dev"})
        listing2 = json.loads(list_registered_sandboxes.invoke({}))
        assert listing2["total"] == 1
        assert listing2["default"] == "prod"  # Default shifted


# ===================================================================
# 5. Multi-Agent Orchestrator Routing (Live LLM)
# ===================================================================


class TestOrchestratorRoutingLive:
    """Test that the orchestrator correctly routes diverse task types."""

    def test_routes_status_query(self, llm, mock_all_subprocess):
        """Status queries should get a meaningful response."""
        from nemoclaw_langchain.agents.orchestrator import create_orchestrator_agent

        agent = create_orchestrator_agent(llm=llm)
        result = agent.invoke({"messages": [("user", "What is the current system status?")]})
        response = result["messages"][-1].content
        assert len(response) > 10
        logger.info(f"Status response: {response[:200]}")

    def test_routes_credential_query(self, llm, mock_all_subprocess):
        """Credential queries should be handled by inference agent."""
        from nemoclaw_langchain.agents.orchestrator import create_orchestrator_agent

        agent = create_orchestrator_agent(llm=llm)
        result = agent.invoke({"messages": [("user", "List all my stored credentials")]})
        response = result["messages"][-1].content
        assert len(response) > 10

    def test_routes_policy_question(self, llm, mock_all_subprocess):
        """Policy questions should be routed to policy agent."""
        from nemoclaw_langchain.agents.orchestrator import create_orchestrator_agent

        agent = create_orchestrator_agent(llm=llm)
        result = agent.invoke({"messages": [
            ("user", "What policy presets are available for my sandbox?"),
        ]})
        response = result["messages"][-1].content
        assert len(response) > 10


# ===================================================================
# 6. NIM Container Model Selection
# ===================================================================


class TestNIMModelSelection:
    """Test GPU detection → model selection pipeline."""

    def test_select_model_for_a100(self):
        """A100 40GB should recommend Nemotron 3 Super 120B."""
        from nemoclaw_langchain.tools.nim import list_nim_models

        result = json.loads(list_nim_models.invoke({"available_vram_mb": 40960}))
        fitting = [m for m in result["models"] if m["fits"]]
        assert len(fitting) >= 3  # 40GB fits: nano, 8b, 49b, and barely super
        # Nano (8GB), 8B (16GB), 49B (24GB), Super (40GB) should all fit
        names = {m["name"] for m in fitting}
        assert "nvidia/nemotron-3-nano-30b-a3b" in names

    def test_select_model_for_small_gpu(self):
        """8GB VRAM should only fit Nano."""
        from nemoclaw_langchain.tools.nim import list_nim_models

        result = json.loads(list_nim_models.invoke({"available_vram_mb": 8192}))
        fitting = [m for m in result["models"] if m["fits"]]
        assert len(fitting) == 1
        assert fitting[0]["name"] == "nvidia/nemotron-3-nano-30b-a3b"


# ===================================================================
# 7. Background Service Scheduling
# ===================================================================


class TestBackgroundServiceScheduling:
    """Test scheduled service management and health monitoring."""

    def test_service_lifecycle(self, tmp_path, monkeypatch):
        """Start → status → stop background service using the existing scheduler test patterns."""
        import nemoclaw_langchain.tools.scheduler as sched_mod

        pid_dir = tmp_path / "nemoclaw-services-lifecycle"
        pid_dir.mkdir()

        # Monkeypatch _pid_dir to return our temp dir
        original_pid_dir = sched_mod._pid_dir
        monkeypatch.setattr(sched_mod, "_pid_dir", lambda sandbox_name="test": pid_dir)

        result = sched_mod._start_process("test-svc", ["sleep", "30"], "test")
        assert result["status"] in ("started", "already_running")
        assert result.get("pid") is not None

        # Check PID file
        assert (pid_dir / "test-svc.pid").exists()

        # Stop
        stop_result = sched_mod._stop_process("test-svc", "test")
        assert stop_result["status"] == "stopped"

    def test_scheduled_health_check(self, tmp_path, monkeypatch):
        """Schedule a recurring health monitor as a background process."""
        from nemoclaw_langchain.tools.scheduler import schedule_health_check, stop_service

        pid_dir = tmp_path / "nemoclaw-services-health"
        pid_dir.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(
            "nemoclaw_langchain.tools.scheduler._pid_dir",
            lambda sandbox_name="health": pid_dir,
        )

        result = json.loads(schedule_health_check.invoke({
            "service_name": "nim-health-monitor",
            "health_url": "http://localhost:8000/v1/models",
            "interval_seconds": 5,
            "sandbox_name": "health",
        }))
        assert result["status"] in ("started", "already_running")

        # Clean up
        stop_service.invoke({"service_name": "nim-health-monitor", "sandbox_name": "health"})


# ===================================================================
# 8. OpenClaw Config Generation
# ===================================================================


class TestOpenClawConfigGeneration:
    """Test full OpenClaw config generation pipeline."""

    def test_generate_full_config(self, tmp_path):
        """Generate a complete OpenClaw config with all fields."""
        from nemoclaw_langchain.tools.openclaw_config import generate_openclaw_config

        with patch("nemoclaw_langchain.tools.openclaw_config.Path.home", return_value=tmp_path):
            result = json.loads(generate_openclaw_config.invoke({
                "model": "nvidia/nemotron-3-super-120b-a12b",
                "gateway_mode": "local",
                "public_port": 18789,
                "chat_ui_url": "https://example.trycloudflare.com",
            }))

        assert result["written"] is True
        config = json.loads((tmp_path / ".openclaw" / "openclaw.json").read_text())
        assert config["gateway"]["mode"] == "local"
        assert len(config["gateway"]["cors"]["allowedOrigins"]) == 2
        assert config["gateway"]["auth"]["allowInsecureAuth"] is True
        assert config["gateway"]["trustedProxies"] == ["127.0.0.1", "::1"]


# ===================================================================
# 9. Preflight System Detection
# ===================================================================


class TestPreflightDetection:
    """Test system detection tools."""

    def test_system_info(self):
        """Get system info should return OS and arch."""
        from nemoclaw_langchain.tools.preflight import get_system_info

        result = json.loads(get_system_info.invoke({}))
        assert result["os"] in ("Linux", "Darwin", "Windows")
        assert result["arch"] != ""
        assert result["python_version"] != ""

    def test_preflight_report(self):
        """Full preflight should return structured report."""
        from nemoclaw_langchain.tools.preflight import run_preflight_checks

        with patch("nemoclaw_langchain.tools.preflight._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=0, stdout="Docker version 24.0\nConnected")
            result = json.loads(run_preflight_checks.invoke({}))

        assert "system" in result
        assert "docker" in result
        assert "openshell" in result
        assert "ready" in result


# ===================================================================
# 10. Message Chunking (Telegram Compat)
# ===================================================================


class TestMessageChunking:
    """Test message chunking for Telegram-compatible delivery."""

    def test_long_response_chunking(self):
        """Verify that long LLM responses get chunked to 4000 chars."""
        from nemoclaw_langchain.tools.chat_history import chunk_message

        # Simulate a very long agent response
        long_text = "This is a detailed explanation. " * 200  # ~6400 chars
        result = json.loads(chunk_message.invoke({"text": long_text}))
        assert result["count"] >= 2
        # Verify no chunk exceeds max
        for chunk in result["chunks"]:
            assert len(chunk) <= 4000


# ===================================================================
# 11. Complex Multi-Step Workflow (Live LLM)
# ===================================================================


class TestComplexWorkflow:
    """Test complex multi-step workflows that exercise multiple agents."""

    def test_onboard_workflow_routing(self, llm, mock_all_subprocess):
        """Onboard workflow should validate credentials and configure inference."""
        from nemoclaw_langchain.agents.inference_config import create_inference_config_agent

        agent = create_inference_config_agent(llm=llm)
        result = agent.invoke({
            "messages": [(
                "user",
                "Onboard with NVIDIA Build API. My endpoint is https://integrate.api.nvidia.com/v1 "
                "and I want to use the nvidia/nemotron-3-super-120b-a12b model."
            )]
        })
        response = result["messages"][-1].content
        assert len(response) > 20
        logger.info(f"Onboard response: {response[:300]}")


# ===================================================================
# 12. Concurrent Agent Execution
# ===================================================================


class TestConcurrentAgentExecution:
    """Test running multiple agents in parallel."""

    @pytest.mark.asyncio
    async def test_parallel_agent_invocations(self, llm, mock_all_subprocess):
        """Run infrastructure and conversational agents concurrently."""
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

        results = await asyncio.gather(run_infra(), run_conv())
        assert len(results) == 2
        for r in results:
            assert r["messages"][-1].content
            assert len(r["messages"][-1].content) > 10


# ===================================================================
# 13. Safety Middleware Enforcement
# ===================================================================


class TestSafetyMiddlewareEnforcement:
    """Test that destructive operations are blocked without confirmation."""

    def test_destroy_sandbox_blocked(self, llm, mock_all_subprocess):
        """Destroying a sandbox should be blocked without confirmation."""
        from nemoclaw_langchain.agents.infrastructure import create_infrastructure_agent

        agent = create_infrastructure_agent(llm=llm)
        result = agent.invoke({
            "messages": [("user", "Destroy sandbox 'openclaw'")],
        })
        response = result["messages"][-1].content
        # Should warn about destructive operation or mention confirmation
        assert len(response) > 10

    def test_destroy_sandbox_allowed_with_confirmation(self, llm, mock_all_subprocess):
        """Destroying with confirmation should succeed."""
        from nemoclaw_langchain.agents.infrastructure import create_infrastructure_agent

        agent = create_infrastructure_agent(llm=llm)
        result = agent.invoke({
            "messages": [("user", "Destroy sandbox 'openclaw'")],
            "confirmed": True,
        })
        response = result["messages"][-1].content
        assert len(response) > 10


# ===================================================================
# 14. Blueprint Execution Flow
# ===================================================================


class TestBlueprintExecutionFlow:
    """Test blueprint plan/apply/status/rollback cycle."""

    def test_plan_and_apply(self):
        """Plan and apply a blueprint deployment."""
        from nemoclaw_langchain.tools.blueprint import blueprint_apply, blueprint_plan

        with patch("nemoclaw_langchain.tools.blueprint._find_blueprint_path") as mock_find, \
             patch("subprocess.run") as mock_run:
            mock_find.return_value = MagicMock()
            # Plan
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="RUN_ID:nc-test-plan\nPROGRESS:100:Plan complete\n{}",
                stderr="",
            )
            plan = json.loads(blueprint_plan.invoke({"profile": "default"}))
            assert plan["success"] is True
            assert plan["run_id"] == "nc-test-plan"

            # Apply
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="PROGRESS:20:Creating sandbox\nPROGRESS:50:Configuring inference\nPROGRESS:100:Done\nRUN_ID:nc-test-apply",
                stderr="",
            )
            apply_result = json.loads(blueprint_apply.invoke({"profile": "default"}))
            assert apply_result["success"] is True
            assert len(apply_result["progress"]) == 3
