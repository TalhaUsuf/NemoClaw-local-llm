# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for rate limiting middleware."""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest

from nemoclaw_langchain.middleware.rate_limit import RateLimitMiddleware


class TestRateLimitMiddleware:
    """Tests for the RateLimitMiddleware class."""

    def test_under_threshold_passes(self):
        """Calls under the threshold should pass immediately."""
        middleware = RateLimitMiddleware(max_calls=10, window_seconds=60)
        for _ in range(5):
            result = middleware.before_model({"messages": []}, None)
            assert result is None

    def test_tracks_call_count(self):
        """Should track the number of calls."""
        middleware = RateLimitMiddleware(max_calls=10, window_seconds=60)
        for _ in range(5):
            middleware.before_model({"messages": []}, None)
        assert len(middleware.call_times) == 5

    def test_window_expiry(self):
        """Calls outside the window should be removed."""
        middleware = RateLimitMiddleware(max_calls=2, window_seconds=1)

        # Make 2 calls
        middleware.before_model({"messages": []}, None)
        middleware.before_model({"messages": []}, None)

        # Wait for window to expire
        time.sleep(1.1)

        # Should pass (old calls expired)
        result = middleware.before_model({"messages": []}, None)
        assert result is None
        # Old calls should be cleaned up
        assert len(middleware.call_times) <= 1


class TestRateLimitMiddlewareConfiguration:
    """Tests for RateLimitMiddleware configuration."""

    def test_default_config(self):
        """Default config should be 30 calls per 60 seconds."""
        middleware = RateLimitMiddleware()
        assert middleware.max_calls == 30
        assert middleware.window == 60

    def test_custom_config(self):
        """Should accept custom max_calls and window_seconds."""
        middleware = RateLimitMiddleware(max_calls=100, window_seconds=300)
        assert middleware.max_calls == 100
        assert middleware.window == 300
