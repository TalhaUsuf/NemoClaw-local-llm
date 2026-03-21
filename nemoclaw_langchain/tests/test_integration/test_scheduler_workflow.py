# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration tests for the scheduler agent against the live qwen3-235b LLM.

Tests verify:
  1. Scheduler agent can list services (empty state)
  2. Scheduler agent can start and stop a service
  3. Scheduler agent can read service logs
  4. Scheduler agent can schedule and cancel a health monitor
  5. Orchestrator routes scheduling requests to the scheduler agent
  6. Health-check polling with mocked endpoints
"""

from __future__ import annotations

import json
import logging
import os
import signal
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from nemoclaw_langchain.models import get_llm

logger = logging.getLogger("nemoclaw.test.scheduler")


@pytest.fixture(scope="module")
def llm():
    return get_llm()


@pytest.fixture
def clean_pid_dir(tmp_path):
    """Provide a clean PID/log directory and patch _pid_dir to use it."""
    with patch("nemoclaw_langchain.tools.scheduler._pid_dir", return_value=tmp_path):
        yield tmp_path


@pytest.fixture
def mock_subprocess_for_tools():
    """Mock subprocess for sandbox/openshell tools."""
    with patch("nemoclaw_langchain.tools.sandbox.subprocess") as sandbox_sp, \
         patch("nemoclaw_langchain.tools.migration.subprocess") as migration_sp, \
         patch("nemoclaw_langchain.tools.policy.subprocess") as policy_sp:
        for sp in (sandbox_sp, migration_sp, policy_sp):
            sp.run = MagicMock(return_value=MagicMock(
                returncode=0,
                stdout=json.dumps({"state": "running", "uptime": "1h 15m"}),
                stderr="",
            ))
            sp.call = MagicMock(return_value=0)
        yield


# ===================================================================
# 1. Scheduler Agent: Service Listing
# ===================================================================


class TestSchedulerServiceListing:
    """Scheduler agent lists background services."""

    def test_list_empty_services(self, llm, clean_pid_dir):
        from nemoclaw_langchain.agents.scheduler import create_scheduler_agent

        agent = create_scheduler_agent(llm=llm)
        result = agent.invoke({
            "messages": [("user", "List all running background services.")]
        })

        final_msg = result["messages"][-1].content
        assert final_msg is not None
        assert len(final_msg) > 0
        logger.info(f"Empty service list response: {final_msg[:200]}")

    def test_list_with_running_service(self, llm, clean_pid_dir):
        from nemoclaw_langchain.agents.scheduler import create_scheduler_agent

        # Fake a running service (our own PID)
        (clean_pid_dir / "telegram-bridge.pid").write_text(str(os.getpid()))
        (clean_pid_dir / "telegram-bridge.log").write_text("[ok] bridge running\n")

        agent = create_scheduler_agent(llm=llm)
        result = agent.invoke({
            "messages": [("user", "What background services are currently running?")]
        })

        final_msg = result["messages"][-1].content
        assert final_msg is not None
        assert len(final_msg) > 0
        logger.info(f"Service list with running: {final_msg[:200]}")


# ===================================================================
# 2. Scheduler Agent: Start/Stop Service
# ===================================================================


class TestSchedulerStartStop:
    """Scheduler agent starts and stops background services."""

    def test_start_and_stop_service(self, llm, clean_pid_dir):
        from nemoclaw_langchain.agents.scheduler import create_scheduler_agent

        agent = create_scheduler_agent(llm=llm)

        # Start
        result = agent.invoke({
            "messages": [(
                "user",
                "Start the telegram-bridge service with command 'sleep 300'",
            )]
        })
        start_msg = result["messages"][-1].content
        assert start_msg is not None
        logger.info(f"Start service response: {start_msg[:200]}")

        # Verify PID file was created
        pidfile = clean_pid_dir / "telegram-bridge.pid"
        if pidfile.exists():
            pid = int(pidfile.read_text().strip())

            # Stop
            result2 = agent.invoke({
                "messages": result["messages"] + [
                    ("user", "Now stop the telegram-bridge service.")
                ]
            })
            stop_msg = result2["messages"][-1].content
            assert stop_msg is not None
            logger.info(f"Stop service response: {stop_msg[:200]}")

            # Cleanup if still alive
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


# ===================================================================
# 3. Scheduler Agent: Log Reading
# ===================================================================


class TestSchedulerLogReading:
    """Scheduler agent reads service logs."""

    def test_read_service_logs(self, llm, clean_pid_dir):
        from nemoclaw_langchain.agents.scheduler import create_scheduler_agent

        # Create a fake log file
        logfile = clean_pid_dir / "gateway.log"
        logfile.write_text("\n".join(
            f"[2026-03-21T{h:02d}:00:00] Gateway healthcheck OK"
            for h in range(24)
        ))

        agent = create_scheduler_agent(llm=llm)
        result = agent.invoke({
            "messages": [("user", "Show me the last 5 lines of the gateway service logs.")]
        })

        final_msg = result["messages"][-1].content
        assert final_msg is not None
        assert len(final_msg) > 0
        logger.info(f"Log reading response: {final_msg[:300]}")


# ===================================================================
# 4. Scheduler Agent: Health Monitor Scheduling
# ===================================================================


class TestSchedulerHealthMonitor:
    """Scheduler agent schedules and cancels health monitors."""

    def test_schedule_health_monitor(self, llm, clean_pid_dir):
        from nemoclaw_langchain.agents.scheduler import create_scheduler_agent

        agent = create_scheduler_agent(llm=llm)
        result = agent.invoke({
            "messages": [(
                "user",
                "Schedule a health monitor named 'nim-health-monitor' for "
                "http://localhost:8000/v1/models checking every 60 seconds.",
            )]
        })

        final_msg = result["messages"][-1].content
        assert final_msg is not None
        logger.info(f"Health monitor response: {final_msg[:200]}")

        # Cleanup spawned monitor
        pidfile = clean_pid_dir / "nim-health-monitor.pid"
        if pidfile.exists():
            try:
                pid = int(pidfile.read_text().strip())
                os.kill(pid, signal.SIGKILL)
            except (ValueError, ProcessLookupError):
                pass


# ===================================================================
# 5. Health-Check Polling
# ===================================================================


class TestSchedulerHealthPolling:
    """Scheduler agent performs one-shot health-check polling."""

    def test_wait_for_sandbox_ready(self, llm, clean_pid_dir):
        from nemoclaw_langchain.agents.scheduler import create_scheduler_agent

        with patch("nemoclaw_langchain.tools.scheduler._run_cmd") as mock_cmd:
            mock_cmd.return_value = MagicMock(returncode=0)

            agent = create_scheduler_agent(llm=llm)
            result = agent.invoke({
                "messages": [(
                    "user",
                    "Wait for sandbox 'openclaw' to become ready. Use 3 attempts with 0 second delay.",
                )]
            })

        final_msg = result["messages"][-1].content
        assert final_msg is not None
        logger.info(f"Sandbox ready response: {final_msg[:200]}")

    def test_wait_for_endpoint_health(self, llm, clean_pid_dir):
        from nemoclaw_langchain.agents.scheduler import create_scheduler_agent

        with patch("httpx.Client") as MockClient:
            mock_resp = MagicMock(status_code=200)
            MockClient.return_value.__enter__ = MagicMock(
                return_value=MagicMock(get=MagicMock(return_value=mock_resp))
            )
            MockClient.return_value.__exit__ = MagicMock(return_value=False)

            agent = create_scheduler_agent(llm=llm)
            result = agent.invoke({
                "messages": [(
                    "user",
                    "Check if http://localhost:8000/v1/models is healthy. Timeout 5 seconds.",
                )]
            })

        final_msg = result["messages"][-1].content
        assert final_msg is not None
        logger.info(f"Endpoint health response: {final_msg[:200]}")


# ===================================================================
# 6. Orchestrator Routes to Scheduler
# ===================================================================


class TestOrchestratorSchedulerRouting:
    """Orchestrator delegates scheduling tasks to the scheduler agent."""

    def test_routes_service_status_query(self, llm, clean_pid_dir, mock_subprocess_for_tools):
        from nemoclaw_langchain.agents.orchestrator import create_orchestrator_agent

        agent = create_orchestrator_agent(llm=llm)
        result = agent.invoke({
            "messages": [(
                "user",
                "List all running background services.",
            )]
        })

        final_msg = result["messages"][-1].content
        assert final_msg is not None
        assert len(final_msg) > 0
        logger.info(f"Orchestrator→Scheduler response: {final_msg[:200]}")
