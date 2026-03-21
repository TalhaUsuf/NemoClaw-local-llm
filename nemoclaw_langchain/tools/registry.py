# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sandbox registry tools. Ports bin/lib/registry.js.

Tracks all created sandboxes in ~/.nemoclaw/sandboxes.json (mode 600).
Each entry stores: name, model, provider, GPU status, applied policies, timestamps.
"""

from __future__ import annotations

import json
import os
import stat
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.tools import tool

from nemoclaw_langchain.config import SANDBOXES_REGISTRY_PATH

_SECURE_MODE = stat.S_IRUSR | stat.S_IWUSR  # 0o600


def _load_registry() -> dict:
    if SANDBOXES_REGISTRY_PATH.exists():
        return json.loads(SANDBOXES_REGISTRY_PATH.read_text())
    return {"sandboxes": {}, "defaultSandbox": None}


def _save_registry(data: dict) -> None:
    SANDBOXES_REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SANDBOXES_REGISTRY_PATH.write_text(json.dumps(data, indent=2))
    SANDBOXES_REGISTRY_PATH.chmod(_SECURE_MODE)


@tool
def register_sandbox(
    name: str,
    model: str = "",
    provider: str = "",
    gpu_enabled: bool = False,
) -> str:
    """Register a new sandbox in the NemoClaw sandbox registry.

    Args:
        name: RFC-1123 compliant sandbox name.
        model: Model ID configured for this sandbox.
        provider: Provider name (e.g. 'nvidia-nim').
        gpu_enabled: Whether GPU is available.
    """
    reg = _load_registry()
    reg["sandboxes"][name] = {
        "name": name,
        "createdAt": datetime.now(UTC).isoformat(),
        "model": model,
        "provider": provider,
        "nimContainer": f"nemoclaw-nim-{name}" if gpu_enabled else None,
        "gpuEnabled": gpu_enabled,
        "policies": [],
    }
    if reg["defaultSandbox"] is None:
        reg["defaultSandbox"] = name
    _save_registry(reg)
    return json.dumps({"registered": True, "name": name})


@tool
def update_sandbox_registry(
    name: str,
    model: str | None = None,
    provider: str | None = None,
    gpu_enabled: bool | None = None,
    add_policy: str | None = None,
) -> str:
    """Update an existing sandbox entry in the registry.

    Args:
        name: Sandbox name to update.
        model: New model ID (None to keep current).
        provider: New provider name (None to keep current).
        gpu_enabled: New GPU status (None to keep current).
        add_policy: Policy preset name to add (None to skip).
    """
    reg = _load_registry()
    entry = reg["sandboxes"].get(name)
    if not entry:
        return json.dumps({"error": f"Sandbox '{name}' not found in registry."})

    if model is not None:
        entry["model"] = model
    if provider is not None:
        entry["provider"] = provider
    if gpu_enabled is not None:
        entry["gpuEnabled"] = gpu_enabled
    if add_policy and add_policy not in entry.get("policies", []):
        entry.setdefault("policies", []).append(add_policy)

    _save_registry(reg)
    return json.dumps({"updated": True, "name": name, "entry": entry})


@tool
def remove_sandbox_from_registry(name: str) -> str:
    """Remove a sandbox from the registry.

    Args:
        name: Sandbox name to remove.
    """
    reg = _load_registry()
    if name not in reg["sandboxes"]:
        return json.dumps({"error": f"Sandbox '{name}' not in registry."})

    del reg["sandboxes"][name]
    if reg["defaultSandbox"] == name:
        remaining = list(reg["sandboxes"].keys())
        reg["defaultSandbox"] = remaining[0] if remaining else None

    _save_registry(reg)
    return json.dumps({"removed": True, "name": name})


@tool
def list_registered_sandboxes() -> str:
    """List all sandboxes in the registry with their configuration.

    Returns JSON with each sandbox's name, model, provider, GPU status,
    policies, creation time, and whether it is the default.
    """
    reg = _load_registry()
    sandboxes = []
    for name, entry in reg["sandboxes"].items():
        sandboxes.append({
            **entry,
            "is_default": name == reg.get("defaultSandbox"),
        })
    return json.dumps({
        "sandboxes": sandboxes,
        "default": reg.get("defaultSandbox"),
        "total": len(sandboxes),
    })


@tool
def get_registered_sandbox(name: str) -> str:
    """Get a specific sandbox entry from the registry.

    Args:
        name: Sandbox name to look up.
    """
    reg = _load_registry()
    entry = reg["sandboxes"].get(name)
    if not entry:
        return json.dumps({"found": False, "name": name})
    return json.dumps({"found": True, **entry, "is_default": name == reg.get("defaultSandbox")})
