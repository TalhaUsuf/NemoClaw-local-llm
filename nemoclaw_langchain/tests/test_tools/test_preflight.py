# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for system preflight and detection tools."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest


class TestCheckPortAvailable:
    def test_port_available(self):
        from nemoclaw_langchain.tools.preflight import check_port_available

        with patch("nemoclaw_langchain.tools.preflight._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=1, stdout="")
            result = json.loads(check_port_available.invoke({"port": 8080}))
        assert result["available"] is True

    def test_port_in_use(self):
        from nemoclaw_langchain.tools.preflight import check_port_available

        with patch("nemoclaw_langchain.tools.preflight._run_cmd") as mock:
            mock.return_value = MagicMock(
                returncode=0,
                stdout="COMMAND  PID USER   FD   TYPE DEVICE\ndocker   123 root   6u  IPv4",
            )
            result = json.loads(check_port_available.invoke({"port": 8080}))
        assert result["available"] is False


class TestDetectDocker:
    def test_docker_running(self):
        from nemoclaw_langchain.tools.preflight import detect_docker

        with patch("nemoclaw_langchain.tools.preflight._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=0, stdout="Docker version 24.0.0")
            result = json.loads(detect_docker.invoke({}))
        assert result["installed"] is True
        assert result["running"] is True

    def test_docker_not_installed(self):
        from nemoclaw_langchain.tools.preflight import detect_docker

        with patch("nemoclaw_langchain.tools.preflight._run_cmd") as mock:
            mock.side_effect = FileNotFoundError
            result = json.loads(detect_docker.invoke({}))
        assert result["installed"] is False


class TestDetectOllama:
    def test_ollama_running(self):
        from nemoclaw_langchain.tools.preflight import detect_ollama

        with patch("nemoclaw_langchain.tools.preflight._run_cmd") as mock_cmd, \
             patch("httpx.Client") as MockClient:
            mock_cmd.return_value = MagicMock(returncode=0)
            MockClient.return_value.__enter__ = MagicMock(
                return_value=MagicMock(get=MagicMock(return_value=MagicMock(status_code=200)))
            )
            MockClient.return_value.__exit__ = MagicMock(return_value=False)
            result = json.loads(detect_ollama.invoke({}))
        assert result["installed"] is True
        assert result["running"] is True

    def test_ollama_not_installed(self):
        from nemoclaw_langchain.tools.preflight import detect_ollama

        with patch("nemoclaw_langchain.tools.preflight._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=1)
            result = json.loads(detect_ollama.invoke({}))
        assert result["installed"] is False


class TestVersionDetection:
    def test_openshell_version(self):
        from nemoclaw_langchain.tools.preflight import detect_openshell_version

        with patch("nemoclaw_langchain.tools.preflight._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=0, stdout="0.5.0")
            result = json.loads(detect_openshell_version.invoke({}))
        assert result["installed"] is True
        assert result["version"] == "0.5.0"

    def test_openclaw_not_installed(self):
        from nemoclaw_langchain.tools.preflight import detect_openclaw_version

        with patch("nemoclaw_langchain.tools.preflight._run_cmd") as mock:
            mock.side_effect = FileNotFoundError
            result = json.loads(detect_openclaw_version.invoke({}))
        assert result["installed"] is False


class TestGetSystemInfo:
    def test_returns_info(self):
        from nemoclaw_langchain.tools.preflight import get_system_info

        result = json.loads(get_system_info.invoke({}))
        assert "os" in result
        assert "arch" in result
        assert "python_version" in result


class TestRunPreflightChecks:
    def test_preflight_report(self):
        from nemoclaw_langchain.tools.preflight import run_preflight_checks

        with patch("nemoclaw_langchain.tools.preflight._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=1, stdout="")
            result = json.loads(run_preflight_checks.invoke({}))

        assert "system" in result
        assert "docker" in result
        assert "openshell" in result
        assert "ready" in result
