# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Auth validation middleware to check credentials before model calls."""

from __future__ import annotations

import logging
import os

from langchain.agents.middleware import AgentMiddleware

logger = logging.getLogger("nemoclaw.middleware.auth")

# Tools that require credentials
CREDENTIAL_REQUIRED_TOOLS = frozenset({
    "configure_inference",
    "validate_api_key",
})

# Default credential env vars to check
DEFAULT_CREDENTIAL_ENVS = ["NVIDIA_API_KEY", "NIM_API_KEY", "OPENAI_API_KEY"]


class AuthMiddleware(AgentMiddleware):
    """Check that required credentials are available before inference-related operations."""

    def __init__(self, required_env_vars: list[str] | None = None) -> None:
        self._required_env_vars = required_env_vars or DEFAULT_CREDENTIAL_ENVS

    def before_model(self, state, runtime):
        # Check if any credential env var is set
        available = [v for v in self._required_env_vars if os.environ.get(v)]
        if not available:
            logger.warning(
                f"[auth] No credential env vars found. "
                f"Checked: {', '.join(self._required_env_vars)}. "
                f"Some operations may fail."
            )
        return None
