# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inference configuration agent for onboarding and provider management."""

from __future__ import annotations

from langchain.agents import create_agent

from nemoclaw_langchain.middleware.auth import AuthMiddleware
from nemoclaw_langchain.middleware.logging_mw import LoggingMiddleware, log_tool_execution
from nemoclaw_langchain.models import get_llm
from nemoclaw_langchain.tools.credentials import (
    get_credential,
    list_credentials,
    save_credential,
    validate_credential_format,
    write_auth_profile,
)
from nemoclaw_langchain.tools.inference import (
    configure_inference,
    get_inference_status,
    resolve_credential_env_name,
    resolve_endpoint_url,
    validate_api_key,
)
from nemoclaw_langchain.tools.state import get_onboard_config, save_onboard_config

INFERENCE_CONFIG_SYSTEM_PROMPT = """\
You are the Inference Config Agent for NemoClaw.
You manage inference endpoint configuration: onboarding, provider switching,
credential validation, and model selection.

Supported endpoint types:
- build: NVIDIA Build API (https://integrate.api.nvidia.com/v1)
- ncp: NVIDIA Cloud Partner (dynamic URL)
- nim-local: Local NIM (http://nim-service.local:8000/v1)
- vllm: Local vLLM (http://host.openshell.internal:8000/v1)
- ollama: Local Ollama (http://host.openshell.internal:11434/v1)
- custom: User-provided endpoint

Available models:
- nvidia/nemotron-3-super-120b-a12b (default, 131K context, 8K output)
- nvidia/llama-3.1-nemotron-ultra-253b-v1 (131K context, 4K output)
- nvidia/llama-3.3-nemotron-super-49b-v1.5 (131K context, 4K output)
- nvidia/nemotron-3-nano-30b-a3b (131K context, 4K output)

Onboarding workflow:
1. Determine endpoint type
2. Resolve endpoint URL
3. Resolve credential environment variable name
4. Check credentials: get_credential → validate_credential_format
5. If missing, tell user to provide API key and save_credential
6. Validate API key against the endpoint
7. Configure the inference provider via OpenShell
8. Write auth profile for OpenClaw
9. Save onboard configuration

Always validate credentials before configuring the provider.
Report the configuration summary after successful onboarding.
"""


def create_inference_config_agent(llm=None):
    """Create the inference configuration agent."""
    if llm is None:
        llm = get_llm()

    return create_agent(
        model=llm,
        tools=[
            configure_inference,
            validate_api_key,
            get_inference_status,
            get_onboard_config,
            save_onboard_config,
            resolve_endpoint_url,
            resolve_credential_env_name,
            # Credential management
            get_credential,
            save_credential,
            validate_credential_format,
            list_credentials,
            write_auth_profile,
        ],
        system_prompt=INFERENCE_CONFIG_SYSTEM_PROMPT,
        name="inference_config_agent",
        middleware=[LoggingMiddleware(), AuthMiddleware(), log_tool_execution],
    )
