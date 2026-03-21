# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for inference configuration tools."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest


class TestValidateApiKey:
    """Tests for the validate_api_key tool."""

    def test_validate_success(self):
        """Valid API key should return valid=True with model list."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [
                {"id": "model-1"},
                {"id": "model-2"},
            ]
        }

        with patch("nemoclaw_langchain.tools.inference.httpx.Client") as mock_cls:
            mock_client = MagicMock()
            mock_client.get.return_value = mock_response
            mock_cls.return_value.__enter__ = MagicMock(return_value=mock_client)
            mock_cls.return_value.__exit__ = MagicMock(return_value=False)

            from nemoclaw_langchain.tools.inference import validate_api_key

            result = validate_api_key.invoke({
                "api_key": "nvapi-test123",
                "endpoint_url": "https://api.nvidia.com/v1",
            })
            parsed = json.loads(result)
            assert parsed["valid"] is True
            assert len(parsed["models"]) == 2
            assert parsed["error"] is None

    def test_validate_invalid_key(self):
        """Invalid API key should return valid=False with error."""
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"

        with patch("nemoclaw_langchain.tools.inference.httpx.Client") as mock_cls:
            mock_client = MagicMock()
            mock_client.get.return_value = mock_response
            mock_cls.return_value.__enter__ = MagicMock(return_value=mock_client)
            mock_cls.return_value.__exit__ = MagicMock(return_value=False)

            from nemoclaw_langchain.tools.inference import validate_api_key

            result = validate_api_key.invoke({
                "api_key": "invalid-key",
                "endpoint_url": "https://api.nvidia.com/v1",
            })
            parsed = json.loads(result)
            assert parsed["valid"] is False
            assert "401" in parsed["error"]

    def test_validate_timeout(self):
        """Timeout should return valid=False with timeout error."""
        with patch("nemoclaw_langchain.tools.inference.httpx.Client") as mock_cls:
            mock_client = MagicMock()
            mock_client.get.side_effect = httpx.TimeoutException("timeout")
            mock_cls.return_value.__enter__ = MagicMock(return_value=mock_client)
            mock_cls.return_value.__exit__ = MagicMock(return_value=False)

            from nemoclaw_langchain.tools.inference import validate_api_key

            result = validate_api_key.invoke({
                "api_key": "test-key",
                "endpoint_url": "https://api.nvidia.com/v1",
            })
            parsed = json.loads(result)
            assert parsed["valid"] is False
            assert "timed out" in parsed["error"].lower()


class TestConfigureInference:
    """Tests for the configure_inference tool."""

    def test_configure_create_provider(self):
        """Should create provider and set inference route."""
        with patch("nemoclaw_langchain.tools.inference._run_cmd") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

            from nemoclaw_langchain.tools.inference import configure_inference

            result = configure_inference.invoke({
                "provider_name": "nvidia",
                "provider_type": "openai",
                "endpoint": "https://api.nvidia.com/v1",
                "model": "nemotron-3-super-120b",
            })
            assert "created" in result.lower() or "route set" in result.lower()
            assert mock_run.call_count == 2  # create + set route

    def test_configure_update_existing(self):
        """Should update provider when it already exists."""
        call_count = [0]

        def side_effect(args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                # First call: create fails with "already exists"
                return MagicMock(returncode=1, stdout="", stderr="already exists")
            # Subsequent calls succeed
            return MagicMock(returncode=0, stdout="", stderr="")

        with patch("nemoclaw_langchain.tools.inference._run_cmd", side_effect=side_effect):
            from nemoclaw_langchain.tools.inference import configure_inference

            result = configure_inference.invoke({
                "provider_name": "nvidia",
                "endpoint": "https://api.nvidia.com/v1",
                "model": "nemotron-3-super-120b",
            })
            assert "updated" in result.lower() or "route set" in result.lower()


class TestGetInferenceStatus:
    """Tests for the get_inference_status tool."""

    def test_status_configured(self):
        """Should return configured inference status."""
        with patch("nemoclaw_langchain.tools.inference._run_cmd") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout=json.dumps({
                    "provider": "nvidia",
                    "model": "nemotron-3-super-120b",
                    "endpoint": "https://api.nvidia.com/v1",
                }),
                stderr="",
            )
            with patch("nemoclaw_langchain.tools.sandbox._is_inside_sandbox", return_value=False):
                from nemoclaw_langchain.tools.inference import get_inference_status

                result = get_inference_status.invoke({})
                parsed = json.loads(result)
                assert parsed["configured"] is True
                assert parsed["provider"] == "nvidia"
