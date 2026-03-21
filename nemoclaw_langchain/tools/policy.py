# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Policy management tools for LangChain agents."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import yaml
from langchain_core.tools import tool

from nemoclaw_langchain.config import POLICY_PRESETS

# Locate policy files relative to project root
_POLICIES_DIR = Path(__file__).parent.parent.parent / "nemoclaw-blueprint" / "policies"
_PRESETS_DIR = _POLICIES_DIR / "presets"


@tool
def apply_policy(
    sandbox_name: str = "openclaw",
    policy_file: str = "",
    preset_name: str = "",
) -> str:
    """Apply a network/filesystem policy to an OpenShell sandbox. Provide either a policy file path or a preset name."""
    if preset_name:
        preset_path = _PRESETS_DIR / f"{preset_name}.yaml"
        if not preset_path.exists():
            return f"Preset '{preset_name}' not found. Available: {', '.join(POLICY_PRESETS)}"
        policy_file = str(preset_path)
    elif not policy_file:
        # Apply base policy
        base_policy = _POLICIES_DIR / "openclaw-sandbox.yaml"
        if not base_policy.exists():
            return "Base policy file not found."
        policy_file = str(base_policy)

    result = subprocess.run(
        ["openshell", "policy", "set", "--sandbox", sandbox_name, "--file", policy_file],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    if result.returncode != 0:
        return f"Error applying policy: {result.stderr}"
    return f"Policy applied to sandbox '{sandbox_name}' from {policy_file}."


@tool
def list_policies(sandbox_name: str = "openclaw") -> str:
    """List active policies for an OpenShell sandbox."""
    result = subprocess.run(
        ["openshell", "policy", "list", "--sandbox", sandbox_name, "--json"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if result.returncode != 0:
        return f"Error listing policies: {result.stderr}"
    return result.stdout or "No active policies."


@tool
def get_available_presets() -> str:
    """List available policy presets (slack, docker, telegram, etc.) with their descriptions."""
    presets: list[dict] = []

    for preset_name in POLICY_PRESETS:
        preset_path = _PRESETS_DIR / f"{preset_name}.yaml"
        description = ""
        if preset_path.exists():
            try:
                with preset_path.open() as f:
                    data = yaml.safe_load(f)
                preset_info = data.get("preset", {})
                description = preset_info.get("description", "")
            except (yaml.YAMLError, OSError):
                pass
        presets.append({"name": preset_name, "description": description})

    return json.dumps(presets, indent=2)
