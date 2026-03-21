# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for sandbox lifecycle tools. Mirrors status.test.ts patterns."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest


class TestCreateSandbox:
    """Tests for the create_sandbox tool."""

    def test_create_sandbox_success(self):
        """Creating a sandbox should call openshell with correct args."""
        with patch("nemoclaw_langchain.tools.sandbox._run_cmd") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

            from nemoclaw_langchain.tools.sandbox import create_sandbox

            result = create_sandbox.invoke({
                "name": "test-sandbox",
                "image": "test-image:latest",
                "forward_ports": [8080],
            })
            assert "created successfully" in result
            mock_run.assert_called_once()
            call_args = mock_run.call_args[0][0]
            assert "openshell" in call_args
            assert "--name" in call_args
            assert "test-sandbox" in call_args

    def test_create_sandbox_already_exists(self):
        """Creating an existing sandbox should report reuse."""
        with patch("nemoclaw_langchain.tools.sandbox._run_cmd") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1, stdout="", stderr="already exists"
            )

            from nemoclaw_langchain.tools.sandbox import create_sandbox

            result = create_sandbox.invoke({"name": "openclaw"})
            assert "already exists" in result
            assert "reusing" in result.lower()

    def test_create_sandbox_failure(self):
        """Creating a sandbox with error should report the error."""
        with patch("nemoclaw_langchain.tools.sandbox._run_cmd") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1, stdout="", stderr="permission denied"
            )

            from nemoclaw_langchain.tools.sandbox import create_sandbox

            result = create_sandbox.invoke({"name": "openclaw"})
            assert "error" in result.lower()


class TestDestroySandbox:
    """Tests for the destroy_sandbox tool."""

    def test_destroy_sandbox_success(self):
        """Destroying a sandbox should stop and remove it."""
        with patch("nemoclaw_langchain.tools.sandbox._run_cmd") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

            from nemoclaw_langchain.tools.sandbox import destroy_sandbox

            result = destroy_sandbox.invoke({"name": "openclaw"})
            assert "stopped and removed" in result.lower()
            assert mock_run.call_count == 2  # stop + remove


class TestGetSandboxStatus:
    """Tests for the get_sandbox_status tool."""

    def test_status_running(self):
        """Should report running state with uptime."""
        with patch("nemoclaw_langchain.tools.sandbox._run_cmd") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=json.dumps({"state": "running", "uptime": "2h 30m"}),
                stderr="",
            )
            with patch("nemoclaw_langchain.tools.sandbox._is_inside_sandbox", return_value=False):
                from nemoclaw_langchain.tools.sandbox import get_sandbox_status

                result = get_sandbox_status.invoke({"name": "openclaw"})
                parsed = json.loads(result)
                assert parsed["running"] is True
                assert parsed["uptime"] == "2h 30m"
                assert parsed["inside_sandbox"] is False

    def test_status_not_running(self):
        """Should report not running when sandbox is down."""
        with patch("nemoclaw_langchain.tools.sandbox._run_cmd") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=1, stdout="", stderr="not found"
            )
            with patch("nemoclaw_langchain.tools.sandbox._is_inside_sandbox", return_value=False):
                from nemoclaw_langchain.tools.sandbox import get_sandbox_status

                result = get_sandbox_status.invoke({"name": "openclaw"})
                parsed = json.loads(result)
                assert parsed["running"] is False

    def test_status_inside_sandbox(self):
        """Inside sandbox should not call openshell, should report inside_sandbox=True."""
        with patch("nemoclaw_langchain.tools.sandbox._is_inside_sandbox", return_value=True):
            with patch("nemoclaw_langchain.tools.sandbox._run_cmd") as mock_run:
                from nemoclaw_langchain.tools.sandbox import get_sandbox_status

                result = get_sandbox_status.invoke({"name": "openclaw"})
                parsed = json.loads(result)
                assert parsed["inside_sandbox"] is True
                mock_run.assert_not_called()

    def test_status_custom_sandbox_name(self):
        """Should use the provided sandbox name."""
        with patch("nemoclaw_langchain.tools.sandbox._run_cmd") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=json.dumps({"state": "running", "uptime": "1h"}),
                stderr="",
            )
            with patch("nemoclaw_langchain.tools.sandbox._is_inside_sandbox", return_value=False):
                from nemoclaw_langchain.tools.sandbox import get_sandbox_status

                result = get_sandbox_status.invoke({"name": "my-sandbox"})
                parsed = json.loads(result)
                assert parsed["name"] == "my-sandbox"


class TestStreamLogs:
    """Tests for the stream_logs tool."""

    def test_logs_sandbox_not_running(self):
        """Should report no logs when sandbox is down."""
        with patch("nemoclaw_langchain.tools.sandbox._is_inside_sandbox", return_value=False):
            with patch("nemoclaw_langchain.tools.sandbox._run_cmd") as mock_run:
                mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="")

                from nemoclaw_langchain.tools.sandbox import stream_logs

                result = stream_logs.invoke({"name": "openclaw"})
                assert "not running" in result.lower()
