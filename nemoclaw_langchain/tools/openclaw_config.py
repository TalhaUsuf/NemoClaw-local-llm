# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenClaw configuration generation and sandbox entrypoint setup.

Fills gaps for:
  - Full ~/.openclaw/config.json generation (from scripts/nemoclaw-start.sh)
  - Gateway mode, CORS, auth settings
  - Model defaults
  - Plugin installation inside sandbox
  - Auto-device-pairing configuration
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

from langchain_core.tools import tool


@tool
def generate_openclaw_config(
    model: str = "nvidia/nemotron-3-super-120b-a12b",
    gateway_mode: str = "local",
    public_port: int = 18789,
    chat_ui_url: str = "",
    allow_insecure_auth: bool = True,
    disable_device_auth: bool = True,
) -> str:
    """Generate the full ~/.openclaw/openclaw.json configuration file.

    Matches scripts/nemoclaw-start.sh fix_openclaw_config() behaviour:
    - Sets primary model
    - Configures gateway mode (local)
    - Sets CORS allowed origins
    - Configures auth settings for sandbox
    - Sets trusted proxies

    Args:
        model: Primary model ID.
        gateway_mode: Gateway mode ('local' for sandbox).
        public_port: Dashboard port for CORS origins.
        chat_ui_url: External chat UI URL for CORS.
        allow_insecure_auth: Allow insecure auth in sandbox (default True for dev).
        disable_device_auth: Disable device auth in sandbox (default True for dev).
    """
    home = Path.home()
    config_path = home / ".openclaw" / "openclaw.json"

    # Load existing config or create new
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text())
        except (json.JSONDecodeError, PermissionError):
            config = {}
    else:
        config = {}

    # Set agent model defaults
    config.setdefault("agents", {}).setdefault("defaults", {}).setdefault("model", {})
    config["agents"]["defaults"]["model"]["primary"] = model

    # Set gateway configuration
    config.setdefault("gateway", {})
    config["gateway"]["mode"] = gateway_mode

    # CORS origins
    origins = [f"http://127.0.0.1:{public_port}"]
    if chat_ui_url:
        origins.append(chat_ui_url)
    config["gateway"].setdefault("cors", {})
    config["gateway"]["cors"]["allowedOrigins"] = origins

    # Auth settings (for sandbox/dev mode)
    config["gateway"].setdefault("auth", {})
    config["gateway"]["auth"]["allowInsecureAuth"] = allow_insecure_auth
    config["gateway"]["auth"]["dangerouslyDisableDeviceAuth"] = disable_device_auth

    # Trusted proxies
    config["gateway"]["trustedProxies"] = ["127.0.0.1", "::1"]

    # Write config
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2))
    config_path.chmod(stat.S_IRUSR | stat.S_IWUSR)  # 0o600

    return json.dumps({
        "written": True,
        "path": str(config_path),
        "model": model,
        "gateway_mode": gateway_mode,
    })


@tool
def get_openclaw_config() -> str:
    """Read the current ~/.openclaw/openclaw.json configuration."""
    home = Path.home()
    config_path = home / ".openclaw" / "openclaw.json"

    if not config_path.exists():
        return json.dumps({"exists": False, "config": None})

    try:
        config = json.loads(config_path.read_text())
        return json.dumps({"exists": True, "config": config})
    except (json.JSONDecodeError, PermissionError) as e:
        return json.dumps({"exists": True, "error": str(e)})


@tool
def setup_sandbox_entrypoint(
    sandbox_name: str = "openclaw",
    model: str = "nvidia/nemotron-3-super-120b-a12b",
    public_port: int = 18789,
) -> str:
    """Configure a sandbox for first-run, matching scripts/nemoclaw-start.sh.

    Steps (matches the entrypoint script):
    1. Generate OpenClaw config with gateway settings
    2. Write auth profile
    3. Set default model

    Args:
        sandbox_name: Name of the sandbox to configure.
        model: Default model to set.
        public_port: Dashboard port.
    """
    import subprocess

    steps: list[str] = []

    # Step 1: Generate config
    from nemoclaw_langchain.tools.openclaw_config import generate_openclaw_config
    config_result = json.loads(generate_openclaw_config.invoke({
        "model": model,
        "public_port": public_port,
    }))
    steps.append(f"Generated config: {config_result.get('path', 'unknown')}")

    # Step 2: Write auth profile
    from nemoclaw_langchain.tools.credentials import write_auth_profile
    auth_result = json.loads(write_auth_profile.invoke({}))
    if auth_result.get("success"):
        steps.append(f"Auth profile written: {auth_result.get('path', 'unknown')}")
    else:
        steps.append(f"Auth profile skipped: {auth_result.get('error', 'no API key')}")

    # Step 3: Set default model (if openclaw available)
    try:
        result = subprocess.run(
            ["openclaw", "models", "set", model],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0:
            steps.append(f"Default model set: {model}")
        else:
            steps.append(f"Model set skipped: {result.stderr[:100]}")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        steps.append("Model set skipped: openclaw not available")

    return json.dumps({
        "configured": True,
        "sandbox": sandbox_name,
        "steps": steps,
    })


@tool
def get_dashboard_url(
    public_port: int = 18789,
    include_token: bool = True,
) -> str:
    """Generate dashboard URL with auth token (matches nemoclaw-start.sh print_dashboard_urls).

    Args:
        public_port: Dashboard port.
        include_token: Whether to include auth token in URL.
    """
    home = Path.home()
    config_path = home / ".openclaw" / "openclaw.json"

    token = ""
    if include_token and config_path.exists():
        try:
            config = json.loads(config_path.read_text())
            token = config.get("gateway", {}).get("auth", {}).get("token", "")
        except (json.JSONDecodeError, PermissionError):
            pass

    base_url = f"http://127.0.0.1:{public_port}"
    if token:
        url = f"{base_url}/#token={token}"
    else:
        url = base_url

    return json.dumps({
        "url": url,
        "port": public_port,
        "has_token": bool(token),
    })
