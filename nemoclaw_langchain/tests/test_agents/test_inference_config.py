# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for inference config agent configuration."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from nemoclaw_langchain.agents.inference_config import (
    INFERENCE_CONFIG_SYSTEM_PROMPT,
    create_inference_config_agent,
)


class TestInferenceConfigAgent:
    """Tests for inference config agent creation and configuration."""

    def test_agent_created_with_correct_tools(self):
        """Agent should be created with all inference configuration tools."""
        with patch("nemoclaw_langchain.agents.inference_config.create_agent") as mock_create:
            mock_create.return_value = MagicMock()
            mock_llm = MagicMock()

            create_inference_config_agent(llm=mock_llm)

            call_kwargs = mock_create.call_args
            tools = call_kwargs.kwargs.get("tools", call_kwargs[1].get("tools", []))
            tool_names = [t.name for t in tools]

            assert "configure_inference" in tool_names
            assert "validate_api_key" in tool_names
            assert "get_inference_status" in tool_names
            assert "get_onboard_config" in tool_names
            assert "save_onboard_config" in tool_names

    def test_agent_has_inference_prompt(self):
        """Agent should have prompts about supported endpoints and models."""
        assert "Inference Config Agent" in INFERENCE_CONFIG_SYSTEM_PROMPT
        assert "build" in INFERENCE_CONFIG_SYSTEM_PROMPT
        assert "nemotron" in INFERENCE_CONFIG_SYSTEM_PROMPT.lower()

    def test_agent_has_auth_middleware(self):
        """Agent should have auth middleware for credential checking."""
        with patch("nemoclaw_langchain.agents.inference_config.create_agent") as mock_create:
            mock_create.return_value = MagicMock()
            mock_llm = MagicMock()

            create_inference_config_agent(llm=mock_llm)

            call_kwargs = mock_create.call_args
            middleware = call_kwargs.kwargs.get("middleware", call_kwargs[1].get("middleware", []))
            middleware_types = [type(m).__name__ for m in middleware if hasattr(m, '__class__')]
            assert any("Auth" in t for t in middleware_types)
