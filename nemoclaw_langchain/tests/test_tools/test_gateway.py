# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for gateway, port forwarding, and sandbox file operation tools."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, call, patch

import pytest


class TestStartGateway:
    def test_start_success(self):
        from nemoclaw_langchain.tools.gateway import start_gateway

        with patch("nemoclaw_langchain.tools.gateway._run_cmd") as mock, \
             patch("time.sleep"):
            # Destroy returns ok, start returns ok, status returns Connected
            mock.side_effect = [
                MagicMock(returncode=0),  # destroy
                MagicMock(returncode=0),  # start
                MagicMock(returncode=0, stdout="Connected"),  # status check
            ]
            result = json.loads(start_gateway.invoke({}))

        assert result["started"] is True
        assert result["status"] == "Connected"

    def test_start_failure(self):
        from nemoclaw_langchain.tools.gateway import start_gateway

        with patch("nemoclaw_langchain.tools.gateway._run_cmd") as mock:
            mock.side_effect = [
                MagicMock(returncode=0),  # destroy
                MagicMock(returncode=1, stderr="Docker not running"),  # start fails
            ]
            result = json.loads(start_gateway.invoke({}))

        assert result["started"] is False


class TestStopGateway:
    def test_stop(self):
        from nemoclaw_langchain.tools.gateway import stop_gateway

        with patch("nemoclaw_langchain.tools.gateway._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=0)
            result = json.loads(stop_gateway.invoke({}))

        assert result["stopped"] is True


class TestGetGatewayStatus:
    def test_connected(self):
        from nemoclaw_langchain.tools.gateway import get_gateway_status

        with patch("nemoclaw_langchain.tools.gateway._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=0, stdout="Connected to gateway")
            result = json.loads(get_gateway_status.invoke({}))

        assert result["connected"] is True


class TestPortForwarding:
    def test_start_forward(self):
        from nemoclaw_langchain.tools.gateway import start_port_forward

        with patch("nemoclaw_langchain.tools.gateway._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=0)
            result = json.loads(start_port_forward.invoke({
                "sandbox_name": "openclaw",
                "local_port": 18789,
                "remote_port": 18789,
            }))

        assert result["forwarding"] is True

    def test_stop_forward(self):
        from nemoclaw_langchain.tools.gateway import stop_port_forward

        with patch("nemoclaw_langchain.tools.gateway._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=0)
            result = json.loads(stop_port_forward.invoke({}))

        assert result["stopped"] is True


class TestSandboxCopy:
    def test_copy_host_to_sandbox(self):
        from nemoclaw_langchain.tools.gateway import sandbox_copy

        with patch("nemoclaw_langchain.tools.gateway._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=0)
            result = json.loads(sandbox_copy.invoke({
                "source": "/tmp/file.txt",
                "destination": "openclaw:/sandbox/file.txt",
            }))

        assert result["copied"] is True

    def test_copy_failure(self):
        from nemoclaw_langchain.tools.gateway import sandbox_copy

        with patch("nemoclaw_langchain.tools.gateway._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=1, stderr="No such file")
            result = json.loads(sandbox_copy.invoke({
                "source": "/nonexistent",
                "destination": "openclaw:/sandbox/",
            }))

        assert result["copied"] is False


class TestSandboxExec:
    def test_exec_success(self):
        from nemoclaw_langchain.tools.gateway import sandbox_exec

        with patch("nemoclaw_langchain.tools.gateway._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=0, stdout="hello world\n", stderr="")
            result = json.loads(sandbox_exec.invoke({
                "sandbox_name": "openclaw",
                "command": "echo hello world",
            }))

        assert result["exit_code"] == 0
        assert "hello world" in result["stdout"]
