# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Credential environment variable resolution. Mirrors onboard/config.ts credential logic."""

from __future__ import annotations

import os

from nemoclaw_langchain.config import CREDENTIAL_ENV_MAP, EndpointType


def resolve_credential_env(endpoint_type: EndpointType) -> str:
    """Return the environment variable name for a given endpoint type."""
    return CREDENTIAL_ENV_MAP.get(endpoint_type, "NVIDIA_API_KEY")


def get_credential(endpoint_type: EndpointType) -> str | None:
    """Read the credential from the environment for a given endpoint type."""
    env_var = resolve_credential_env(endpoint_type)
    return os.environ.get(env_var)


def mask_api_key(api_key: str) -> str:
    """Mask an API key for display. Mirrors validate.ts:maskApiKey."""
    if len(api_key) <= 8:
        return "****"
    last4 = api_key[-4:]
    if api_key.startswith("nvapi-"):
        return f"nvapi-****{last4}"
    return f"****{last4}"
