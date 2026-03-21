# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Credential management tools. Ports bin/lib/credentials.js.

Handles:
  - Load/save credentials to ~/.nemoclaw/credentials.json (mode 600)
  - Credential validation (nvapi-* for NVIDIA)
  - Credential masking in logs
  - Auth profile generation for OpenClaw
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from langchain_core.tools import tool

from nemoclaw_langchain.config import CREDENTIALS_PATH

_SECURE_MODE = stat.S_IRUSR | stat.S_IWUSR  # 0o600


def _load_credentials() -> dict[str, str]:
    """Load credentials from disk."""
    if CREDENTIALS_PATH.exists():
        return json.loads(CREDENTIALS_PATH.read_text())
    return {}


def _save_credentials(creds: dict[str, str]) -> None:
    """Persist credentials with mode 600."""
    CREDENTIALS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CREDENTIALS_PATH.write_text(json.dumps(creds, indent=2))
    CREDENTIALS_PATH.chmod(_SECURE_MODE)


def mask_credential(value: str) -> str:
    """Mask a credential for safe display (matches credentials.js logic)."""
    if not value:
        return "<empty>"
    if value.startswith("nvapi-"):
        return f"nvapi-****{value[-4:]}" if len(value) > 10 else "nvapi-****"
    return f"****{value[-4:]}" if len(value) > 4 else "****"


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool
def get_credential(env_name: str) -> str:
    """Get a credential by environment variable name.

    Lookup chain (matches credentials.js):
      1. Environment variable (if set)
      2. ~/.nemoclaw/credentials.json

    Returns JSON with the credential value (masked) and whether it was found.

    Args:
        env_name: Environment variable name (e.g. 'NVIDIA_API_KEY', 'GITHUB_TOKEN', 'TELEGRAM_BOT_TOKEN').
    """
    # 1. Check env
    val = os.environ.get(env_name)
    if val:
        return json.dumps({
            "found": True,
            "source": "environment",
            "env_name": env_name,
            "masked_value": mask_credential(val),
        })

    # 2. Check credentials file
    creds = _load_credentials()
    val = creds.get(env_name)
    if val:
        return json.dumps({
            "found": True,
            "source": "credentials_file",
            "env_name": env_name,
            "masked_value": mask_credential(val),
        })

    return json.dumps({
        "found": False,
        "source": None,
        "env_name": env_name,
        "masked_value": None,
    })


@tool
def save_credential(env_name: str, value: str) -> str:
    """Save a credential to ~/.nemoclaw/credentials.json (mode 600).

    Also sets the environment variable for the current process so tools can use it.

    Args:
        env_name: Environment variable name (e.g. 'NVIDIA_API_KEY').
        value: The credential value.
    """
    creds = _load_credentials()
    creds[env_name] = value
    _save_credentials(creds)

    # Also set in environment for this process
    os.environ[env_name] = value

    return json.dumps({
        "saved": True,
        "env_name": env_name,
        "masked_value": mask_credential(value),
        "path": str(CREDENTIALS_PATH),
    })


@tool
def validate_credential_format(env_name: str, value: str) -> str:
    """Validate the format of a credential value.

    Checks:
      - NVIDIA_API_KEY must start with 'nvapi-'
      - Non-empty value

    Args:
        env_name: Credential name.
        value: The value to validate.
    """
    if not value or not value.strip():
        return json.dumps({"valid": False, "error": "Credential value is empty."})

    if env_name == "NVIDIA_API_KEY" and not value.startswith("nvapi-"):
        return json.dumps({
            "valid": False,
            "error": "NVIDIA_API_KEY must start with 'nvapi-'. Get one at https://build.nvidia.com/settings/api-keys",
        })

    return json.dumps({"valid": True, "masked_value": mask_credential(value)})


@tool
def list_credentials() -> str:
    """List all stored credentials (masked values only).

    Returns JSON with each credential name, source, and masked value.
    """
    # Env vars to check
    known_keys = ["NVIDIA_API_KEY", "GITHUB_TOKEN", "TELEGRAM_BOT_TOKEN",
                  "NIM_API_KEY", "OPENAI_API_KEY", "SLACK_BOT_TOKEN", "DISCORD_BOT_TOKEN"]

    stored = _load_credentials()
    results = []

    for key in known_keys:
        env_val = os.environ.get(key)
        file_val = stored.get(key)

        if env_val:
            results.append({
                "env_name": key,
                "source": "environment",
                "masked_value": mask_credential(env_val),
            })
        elif file_val:
            results.append({
                "env_name": key,
                "source": "credentials_file",
                "masked_value": mask_credential(file_val),
            })

    return json.dumps({"credentials": results, "total": len(results)})


@tool
def write_auth_profile(
    api_key_env: str = "NVIDIA_API_KEY",
) -> str:
    """Generate an OpenClaw auth profile JSON file.

    Writes to ~/.openclaw/agents/main/agent/auth-profiles.json (mode 600).
    Matches scripts/write-auth-profile.py behavior.

    Args:
        api_key_env: Environment variable name for the API key.
    """
    home = Path.home()
    profile_dir = home / ".openclaw" / "agents" / "main" / "agent"
    profile_path = profile_dir / "auth-profiles.json"

    # Resolve the actual key
    api_key = os.environ.get(api_key_env, "")
    if not api_key:
        creds = _load_credentials()
        api_key = creds.get(api_key_env, "")

    if not api_key:
        return json.dumps({
            "success": False,
            "error": f"No value found for {api_key_env}. Set it in env or save via save_credential.",
        })

    profile = {
        "nvidia:manual": {
            "type": "api_key",
            "provider": "nvidia",
            "keyRef": {"source": "env", "id": api_key_env},
            "profileId": "nvidia:manual",
        }
    }

    profile_dir.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(profile, indent=2))
    profile_path.chmod(_SECURE_MODE)

    return json.dumps({
        "success": True,
        "path": str(profile_path),
        "profile_id": "nvidia:manual",
    })
