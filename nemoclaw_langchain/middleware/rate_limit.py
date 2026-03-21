# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rate limiting middleware for API call frequency control."""

from __future__ import annotations

import logging
import time
from collections import deque

from langchain.agents.middleware import AgentMiddleware

logger = logging.getLogger("nemoclaw.middleware.rate_limit")


class RateLimitMiddleware(AgentMiddleware):
    """Sliding window rate limiter for model calls."""

    def __init__(self, max_calls: int = 30, window_seconds: int = 60) -> None:
        self.max_calls = max_calls
        self.window = window_seconds
        self.call_times: deque[float] = deque()

    def before_model(self, state, runtime):
        now = time.time()

        # Remove calls outside the window
        while self.call_times and now - self.call_times[0] > self.window:
            self.call_times.popleft()

        if len(self.call_times) >= self.max_calls:
            wait = self.window - (now - self.call_times[0])
            logger.warning(f"[rate_limit] Rate limit reached. Waiting {wait:.1f}s")
            time.sleep(wait)

        self.call_times.append(time.time())
        return None
