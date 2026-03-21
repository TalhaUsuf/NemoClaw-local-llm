# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inference configuration tools for LangChain agents."""

from __future__ import annotations

import json
import os
import subprocess

import httpx
from langchain_core.tools import tool

from nemoclaw_langchain.config import CREDENTIAL_ENV_MAP, ENDPOINT_URL_MAP, EndpointType


def _run_cmd(args: list[str], *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=False, timeout=timeout)


@tool
def validate_api_key(api_key: str, endpoint_url: str) -> str:
    """Validate an API key against an inference endpoint by listing available models. Returns validation result as JSON."""
    url = f"{endpoint_url.rstrip('/')}/models"
    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.get(url, headers={"Authorization": f"Bearer {api_key}"})

        if response.status_code != 200:
            body = response.text[:200]
            return json.dumps({
                "valid": False,
                "models": [],
                "error": f"HTTP {response.status_code}: {body}",
            })

        data = response.json()
        models = [m["id"] for m in data.get("data", [])]
        return json.dumps({"valid": True, "models": models, "error": None})

    except httpx.TimeoutException:
        return json.dumps({
            "valid": False,
            "models": [],
            "error": "Request timed out (10s)",
        })
    except Exception as e:
        return json.dumps({
            "valid": False,
            "models": [],
            "error": str(e),
        })


@tool
def configure_inference(
    provider_name: str = "default",
    provider_type: str = "openai",
    endpoint: str = "",
    model: str = "",
    credential_env: str = "NVIDIA_API_KEY",
) -> str:
    """Configure the inference provider in OpenShell by creating a provider and setting the inference route."""
    # Resolve credential from environment
    credential = os.environ.get(credential_env, "")

    # Step 1: Create provider
    provider_args = [
        "openshell", "provider", "create",
        "--name", provider_name,
        "--type", provider_type,
    ]
    if credential:
        provider_args.extend(["--credential", f"OPENAI_API_KEY={credential}"])
    if endpoint:
        provider_args.extend(["--config", f"OPENAI_BASE_URL={endpoint}"])

    result = _run_cmd(provider_args)
    provider_msg = ""
    if result.returncode != 0:
        if "already exists" in (result.stderr or ""):
            # Try update instead
            update_args = [
                "openshell", "provider", "update",
                "--name", provider_name,
            ]
            if credential:
                update_args.extend(["--credential", f"OPENAI_API_KEY={credential}"])
            if endpoint:
                update_args.extend(["--config", f"OPENAI_BASE_URL={endpoint}"])
            _run_cmd(update_args)
            provider_msg = f"Provider '{provider_name}' updated."
        else:
            return f"Error creating provider: {result.stderr}"
    else:
        provider_msg = f"Provider '{provider_name}' created."

    # Step 2: Set inference route
    if model:
        route_result = _run_cmd([
            "openshell", "inference", "set",
            "--provider", provider_name,
            "--model", model,
        ])
        if route_result.returncode != 0:
            return f"{provider_msg} Warning: Failed to set inference route: {route_result.stderr}"

    return f"{provider_msg} Inference route set: {provider_name} -> {model} @ {endpoint}"


@tool
def get_inference_status() -> str:
    """Get the current inference provider configuration from OpenShell."""
    from nemoclaw_langchain.tools.sandbox import _is_inside_sandbox

    if _is_inside_sandbox():
        return json.dumps({
            "configured": False,
            "provider": None,
            "model": None,
            "endpoint": None,
            "inside_sandbox": True,
            "note": "Cannot query inference config from inside sandbox.",
        })

    try:
        result = _run_cmd(["openshell", "inference", "get", "--json"], timeout=5)
        if result.returncode != 0:
            return json.dumps({
                "configured": False,
                "provider": None,
                "model": None,
                "endpoint": None,
                "inside_sandbox": False,
            })

        parsed = json.loads(result.stdout)
        return json.dumps({
            "configured": True,
            "provider": parsed.get("provider"),
            "model": parsed.get("model"),
            "endpoint": parsed.get("endpoint"),
            "inside_sandbox": False,
        })
    except (subprocess.TimeoutExpired, json.JSONDecodeError, FileNotFoundError):
        return json.dumps({
            "configured": False,
            "provider": None,
            "model": None,
            "endpoint": None,
            "inside_sandbox": False,
        })


@tool
def resolve_endpoint_url(endpoint_type: str) -> str:
    """Resolve the inference endpoint URL for a given endpoint type."""
    url = ENDPOINT_URL_MAP.get(endpoint_type, "")  # type: ignore[arg-type]
    if not url:
        return f"Endpoint type '{endpoint_type}' requires a user-provided URL."
    return url


@tool
def resolve_credential_env_name(endpoint_type: str) -> str:
    """Resolve the environment variable name for credentials for a given endpoint type."""
    return CREDENTIAL_ENV_MAP.get(endpoint_type, "NVIDIA_API_KEY")  # type: ignore[arg-type]
