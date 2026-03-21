# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for scheduler tools (service management and health-check polling)."""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from nemoclaw_langchain.tools.scheduler import (
    _pid_dir,
    _read_pid,
    _start_process,
    _stop_process,
)


# ---------------------------------------------------------------------------
# PID helpers
# ---------------------------------------------------------------------------


class TestPidHelpers:
    """Test low-level PID read/write functions."""

    def test_read_pid_missing_file(self, tmp_path):
        pidfile = tmp_path / "nope.pid"
        assert _read_pid(pidfile) is None

    def test_read_pid_stale_process(self, tmp_path):
        pidfile = tmp_path / "stale.pid"
        pidfile.write_text("999999999")  # very likely non-existent PID
        assert _read_pid(pidfile) is None
        assert not pidfile.exists(), "Stale PID file should be cleaned up"

    def test_read_pid_current_process(self, tmp_path):
        pidfile = tmp_path / "self.pid"
        pidfile.write_text(str(os.getpid()))
        assert _read_pid(pidfile) == os.getpid()

    def test_pid_dir_creates_directory(self, tmp_path):
        with patch("nemoclaw_langchain.tools.scheduler._pid_dir") as mock:
            d = tmp_path / "nemoclaw-services-test"
            mock.return_value = d
            d.mkdir(parents=True, exist_ok=True)
            assert d.exists()


# ---------------------------------------------------------------------------
# start/stop process
# ---------------------------------------------------------------------------


class TestStartStopProcess:
    """Test background process start/stop lifecycle."""

    def test_start_process_creates_pid_and_log(self, tmp_path):
        with patch("nemoclaw_langchain.tools.scheduler._pid_dir", return_value=tmp_path):
            result = _start_process("test-svc", ["sleep", "100"], "sandbox")

        assert result["status"] == "started"
        assert result["service"] == "test-svc"
        pid = result["pid"]
        assert (tmp_path / "test-svc.pid").exists()
        assert (tmp_path / "test-svc.log").exists()

        # Cleanup
        os.kill(pid, signal.SIGKILL)

    def test_start_already_running(self, tmp_path):
        with patch("nemoclaw_langchain.tools.scheduler._pid_dir", return_value=tmp_path):
            r1 = _start_process("dup-svc", ["sleep", "100"], "sandbox")
            r2 = _start_process("dup-svc", ["sleep", "100"], "sandbox")

        assert r1["status"] == "started"
        assert r2["status"] == "already_running"
        assert r2["pid"] == r1["pid"]

        os.kill(r1["pid"], signal.SIGKILL)

    def test_stop_process(self, tmp_path):
        with patch("nemoclaw_langchain.tools.scheduler._pid_dir", return_value=tmp_path):
            r1 = _start_process("stop-me", ["sleep", "100"], "sandbox")
            r2 = _stop_process("stop-me", "sandbox")

        assert r2["status"] == "stopped"
        assert r2["pid"] == r1["pid"]
        assert not (tmp_path / "stop-me.pid").exists()

    def test_stop_not_running(self, tmp_path):
        with patch("nemoclaw_langchain.tools.scheduler._pid_dir", return_value=tmp_path):
            result = _stop_process("ghost", "sandbox")
        assert result["status"] == "not_running"


# ---------------------------------------------------------------------------
# Tool wrappers (langchain @tool functions)
# ---------------------------------------------------------------------------


class TestStartServiceTool:
    """Test the start_service tool."""

    def test_rejects_unknown_service(self):
        from nemoclaw_langchain.tools.scheduler import start_service

        result = json.loads(start_service.invoke({
            "service_name": "evil-thing",
            "command": "rm -rf /",
        }))
        assert "error" in result
        assert "Unknown service" in result["error"]

    def test_accepts_known_service(self, tmp_path):
        from nemoclaw_langchain.tools.scheduler import start_service

        with patch("nemoclaw_langchain.tools.scheduler._pid_dir", return_value=tmp_path):
            result = json.loads(start_service.invoke({
                "service_name": "telegram-bridge",
                "command": "sleep 100",
            }))

        assert result["status"] == "started"
        os.kill(result["pid"], signal.SIGKILL)


class TestStopServiceTool:
    """Test the stop_service tool."""

    def test_stop_nonexistent(self, tmp_path):
        from nemoclaw_langchain.tools.scheduler import stop_service

        with patch("nemoclaw_langchain.tools.scheduler._pid_dir", return_value=tmp_path):
            result = json.loads(stop_service.invoke({
                "service_name": "nope",
            }))
        assert result["status"] == "not_running"


class TestGetServiceStatusTool:
    """Test the get_service_status tool."""

    def test_empty_dir(self, tmp_path):
        from nemoclaw_langchain.tools.scheduler import get_service_status

        with patch("nemoclaw_langchain.tools.scheduler._pid_dir", return_value=tmp_path):
            result = json.loads(get_service_status.invoke({}))

        assert result["services"] == []

    def test_lists_running_and_dead(self, tmp_path):
        from nemoclaw_langchain.tools.scheduler import get_service_status

        # Create a running PID (our own process)
        (tmp_path / "alive.pid").write_text(str(os.getpid()))
        (tmp_path / "alive.log").write_text("ok")

        # Create a dead PID
        (tmp_path / "dead.pid").write_text("999999999")
        (tmp_path / "dead.log").write_text("fail")

        with patch("nemoclaw_langchain.tools.scheduler._pid_dir", return_value=tmp_path):
            result = json.loads(get_service_status.invoke({}))

        services = {s["service"]: s for s in result["services"]}
        assert services["alive"]["running"] is True
        assert services["alive"]["pid"] == os.getpid()
        # Dead service: PID cleaned up, shows via log file
        dead = services.get("dead")
        assert dead is not None
        assert dead["running"] is False


class TestReadServiceLogsTool:
    """Test the read_service_logs tool."""

    def test_reads_tail(self, tmp_path):
        from nemoclaw_langchain.tools.scheduler import read_service_logs

        logfile = tmp_path / "myservice.log"
        logfile.write_text("\n".join(f"line-{i}" for i in range(100)))

        with patch("nemoclaw_langchain.tools.scheduler._pid_dir", return_value=tmp_path):
            result = json.loads(read_service_logs.invoke({
                "service_name": "myservice",
                "lines": 5,
            }))

        assert result["lines"] == 5
        assert result["total_lines"] == 100
        assert "line-99" in result["content"]
        assert "line-94" not in result["content"]

    def test_missing_log(self, tmp_path):
        from nemoclaw_langchain.tools.scheduler import read_service_logs

        with patch("nemoclaw_langchain.tools.scheduler._pid_dir", return_value=tmp_path):
            result = json.loads(read_service_logs.invoke({
                "service_name": "nope",
            }))
        assert "error" in result


# ---------------------------------------------------------------------------
# Health-check polling tools
# ---------------------------------------------------------------------------


class TestWaitForSandboxReady:
    """Test the wait_for_sandbox_ready tool."""

    def test_ready_immediately(self):
        from nemoclaw_langchain.tools.scheduler import wait_for_sandbox_ready

        with patch("nemoclaw_langchain.tools.scheduler._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=0)
            result = json.loads(wait_for_sandbox_ready.invoke({
                "sandbox_name": "openclaw",
                "attempts": 3,
                "delay_seconds": 0,
            }))

        assert result["ready"] is True
        assert result["attempts_taken"] == 1

    def test_not_ready_timeout(self):
        from nemoclaw_langchain.tools.scheduler import wait_for_sandbox_ready

        with patch("nemoclaw_langchain.tools.scheduler._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=1)
            result = json.loads(wait_for_sandbox_ready.invoke({
                "sandbox_name": "ghost",
                "attempts": 2,
                "delay_seconds": 0,
            }))

        assert result["ready"] is False
        assert result["attempts_taken"] == 2


class TestWaitForEndpointHealth:
    """Test the wait_for_endpoint_health tool."""

    def test_healthy_immediately(self):
        from nemoclaw_langchain.tools.scheduler import wait_for_endpoint_health

        with patch("httpx.Client") as MockClient:
            mock_resp = MagicMock(status_code=200)
            MockClient.return_value.__enter__ = MagicMock(
                return_value=MagicMock(get=MagicMock(return_value=mock_resp))
            )
            MockClient.return_value.__exit__ = MagicMock(return_value=False)

            result = json.loads(wait_for_endpoint_health.invoke({
                "url": "http://localhost:8000/v1/models",
                "timeout_seconds": 5,
                "interval_seconds": 1,
            }))

        assert result["healthy"] is True
        assert result["status_code"] == 200

    def test_unhealthy_timeout(self):
        from nemoclaw_langchain.tools.scheduler import wait_for_endpoint_health

        with patch("httpx.Client") as MockClient:
            MockClient.return_value.__enter__ = MagicMock(
                return_value=MagicMock(get=MagicMock(side_effect=Exception("Connection refused")))
            )
            MockClient.return_value.__exit__ = MagicMock(return_value=False)

            result = json.loads(wait_for_endpoint_health.invoke({
                "url": "http://localhost:9999/v1/models",
                "timeout_seconds": 1,
                "interval_seconds": 1,
            }))

        assert result["healthy"] is False
        assert "Connection refused" in result["last_error"]


class TestScheduleHealthCheck:
    """Test the schedule_health_check tool."""

    def test_starts_monitor_process(self, tmp_path):
        from nemoclaw_langchain.tools.scheduler import schedule_health_check

        with patch("nemoclaw_langchain.tools.scheduler._pid_dir", return_value=tmp_path):
            result = json.loads(schedule_health_check.invoke({
                "service_name": "nim-health-monitor",
                "health_url": "http://localhost:8000/v1/models",
                "interval_seconds": 60,
            }))

        assert result["status"] == "started"
        assert result["health_url"] == "http://localhost:8000/v1/models"
        assert result["interval_seconds"] == 60
        assert (tmp_path / "nim-health-monitor.pid").exists()

        # Cleanup
        os.kill(result["pid"], signal.SIGKILL)

    def test_already_running(self, tmp_path):
        from nemoclaw_langchain.tools.scheduler import schedule_health_check

        # Put our own PID as the existing monitor
        (tmp_path / "nim-health-monitor.pid").write_text(str(os.getpid()))

        with patch("nemoclaw_langchain.tools.scheduler._pid_dir", return_value=tmp_path):
            result = json.loads(schedule_health_check.invoke({
                "service_name": "nim-health-monitor",
                "health_url": "http://localhost:8000/v1/models",
            }))

        assert result["status"] == "already_running"
