# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for auth middleware."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from nemoclaw_langchain.middleware.auth import AuthMiddleware


class TestAuthMiddleware:
    """Tests for the AuthMiddleware class."""

    def test_credentials_present(self):
        """Should pass through when credentials are present."""
        with patch.dict(os.environ, {"NVIDIA_API_KEY": "nvapi-test"}):
            middleware = AuthMiddleware(required_env_vars=["NVIDIA_API_KEY"])
            result = middleware.before_model({"messages": []}, None)
            assert result is None

    def test_missing_credentials_warning(self, caplog):
        """Should log warning when no credentials are found."""
        with patch.dict(os.environ, {}, clear=True):
            # Remove any existing keys
            env = {k: v for k, v in os.environ.items() if k not in ["NVIDIA_API_KEY", "NIM_API_KEY", "OPENAI_API_KEY"]}
            with patch.dict(os.environ, env, clear=True):
                import logging
                with caplog.at_level(logging.WARNING, logger="nemoclaw.middleware.auth"):
                    middleware = AuthMiddleware(required_env_vars=["NVIDIA_API_KEY"])
                    result = middleware.before_model({"messages": []}, None)
                    assert result is None  # Still passes through
                    assert any("no credential" in r.message.lower() for r in caplog.records)

    def test_custom_env_vars(self):
        """Should check custom env var list."""
        with patch.dict(os.environ, {"MY_CUSTOM_KEY": "value123"}):
            middleware = AuthMiddleware(required_env_vars=["MY_CUSTOM_KEY"])
            result = middleware.before_model({"messages": []}, None)
            assert result is None
