# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for NIM container lifecycle and GPU detection tools."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest


class TestDetectGpu:
    def test_nvidia_gpu(self):
        from nemoclaw_langchain.tools.nim import detect_gpu

        with patch("nemoclaw_langchain.tools.nim._run_cmd") as mock:
            mock.return_value = MagicMock(
                returncode=0,
                stdout="40960, NVIDIA A100-SXM4-40GB\n40960, NVIDIA A100-SXM4-40GB\n",
            )
            result = json.loads(detect_gpu.invoke({}))

        assert result["type"] == "nvidia"
        assert result["count"] == 2
        assert result["totalMemoryMB"] == 81920
        assert result["nimCapable"] is True

    def test_no_gpu(self):
        from nemoclaw_langchain.tools.nim import detect_gpu

        with patch("nemoclaw_langchain.tools.nim._run_cmd") as mock:
            mock.side_effect = FileNotFoundError
            result = json.loads(detect_gpu.invoke({}))

        assert result["type"] == "none"
        assert result["nimCapable"] is False


class TestListNimModels:
    def test_with_vram(self):
        from nemoclaw_langchain.tools.nim import list_nim_models

        result = json.loads(list_nim_models.invoke({"available_vram_mb": 16384}))
        models = result["models"]
        fits = [m for m in models if m["fits"]]
        no_fit = [m for m in models if not m["fits"]]
        assert len(fits) >= 1  # At least nano should fit
        assert len(no_fit) >= 1  # Some won't fit


class TestStartNimContainer:
    def test_start_success(self):
        from nemoclaw_langchain.tools.nim import start_nim_container

        with patch("nemoclaw_langchain.tools.nim._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=0, stdout="abc123", stderr="")
            result = json.loads(start_nim_container.invoke({
                "model_name": "nvidia/nemotron-3-nano-30b-a3b",
            }))

        assert result["started"] is True
        assert result["container"] == "nemoclaw-nim-openclaw"

    def test_unknown_model(self):
        from nemoclaw_langchain.tools.nim import start_nim_container

        result = json.loads(start_nim_container.invoke({"model_name": "fake/model"}))
        assert "error" in result


class TestStopNimContainer:
    def test_stop(self):
        from nemoclaw_langchain.tools.nim import stop_nim_container

        with patch("nemoclaw_langchain.tools.nim._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=0)
            result = json.loads(stop_nim_container.invoke({}))

        assert result["stopped"] is True


class TestGetNimStatus:
    def test_running_healthy(self):
        from nemoclaw_langchain.tools.nim import get_nim_status

        with patch("nemoclaw_langchain.tools.nim._run_cmd") as mock_cmd, \
             patch("httpx.Client") as MockClient:
            mock_cmd.return_value = MagicMock(returncode=0, stdout="running")
            mock_resp = MagicMock(status_code=200)
            MockClient.return_value.__enter__ = MagicMock(
                return_value=MagicMock(get=MagicMock(return_value=mock_resp))
            )
            MockClient.return_value.__exit__ = MagicMock(return_value=False)

            result = json.loads(get_nim_status.invoke({}))

        assert result["container_status"] == "running"
        assert result["healthy"] is True

    def test_not_found(self):
        from nemoclaw_langchain.tools.nim import get_nim_status

        with patch("nemoclaw_langchain.tools.nim._run_cmd") as mock:
            mock.return_value = MagicMock(returncode=1, stdout="")
            result = json.loads(get_nim_status.invoke({}))

        assert result["container_status"] == "not_found"
        assert result["healthy"] is False
