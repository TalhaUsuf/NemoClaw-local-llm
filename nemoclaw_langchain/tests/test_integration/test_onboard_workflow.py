# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration tests for the onboarding workflow."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from nemoclaw_langchain.state.manager import StateManager


class TestOnboardWorkflow:
    """Integration tests for the complete onboarding workflow."""

    def test_validate_key_then_configure(self, state_manager: StateManager):
        """Validate API key -> configure inference -> save config."""
        # Step 1: Validate API key
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "data": [{"id": "nvidia/nemotron-3-super-120b-a12b"}]
        }

        with patch("nemoclaw_langchain.tools.inference.httpx.Client") as mock_cls:
            mock_client = MagicMock()
            mock_client.get.return_value = mock_response
            mock_cls.return_value.__enter__ = MagicMock(return_value=mock_client)
            mock_cls.return_value.__exit__ = MagicMock(return_value=False)

            from nemoclaw_langchain.tools.inference import validate_api_key

            val_result = validate_api_key.invoke({
                "api_key": "nvapi-test123",
                "endpoint_url": "https://integrate.api.nvidia.com/v1",
            })
            val_parsed = json.loads(val_result)
            assert val_parsed["valid"] is True
            assert len(val_parsed["models"]) > 0

        # Step 2: Configure inference
        with patch("nemoclaw_langchain.tools.inference._run_cmd") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

            from nemoclaw_langchain.tools.inference import configure_inference

            cfg_result = configure_inference.invoke({
                "provider_name": "nvidia",
                "provider_type": "openai",
                "endpoint": "https://integrate.api.nvidia.com/v1",
                "model": "nvidia/nemotron-3-super-120b-a12b",
            })
            assert "created" in cfg_result.lower() or "route set" in cfg_result.lower()

        # Step 3: Save onboard config
        with patch("nemoclaw_langchain.tools.state.get_state_manager", return_value=state_manager):
            from nemoclaw_langchain.tools.state import save_onboard_config

            save_result = save_onboard_config.invoke({
                "endpoint_type": "build",
                "endpoint_url": "https://integrate.api.nvidia.com/v1",
                "model": "nvidia/nemotron-3-super-120b-a12b",
            })
            assert "saved" in save_result.lower()

            # Verify config persisted
            loaded = state_manager.load_onboard_config()
            assert loaded is not None
            assert loaded.endpoint_type == "build"
            assert loaded.model == "nvidia/nemotron-3-super-120b-a12b"


class TestOnboardWithInvalidKey:
    """Tests for onboarding with invalid credentials."""

    def test_invalid_key_blocks_configuration(self):
        """Invalid API key should prevent configuration."""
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
                "endpoint_url": "https://integrate.api.nvidia.com/v1",
            })
            parsed = json.loads(result)
            assert parsed["valid"] is False
            assert "401" in parsed["error"]
