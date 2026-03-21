# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration models and constants for NemoClaw LangChain."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

HOME = Path.home()
NEMOCLAW_DIR = HOME / ".nemoclaw"
STATE_DIR = NEMOCLAW_DIR / "state"
CONFIG_PATH = NEMOCLAW_DIR / "config.json"
BLUEPRINTS_DIR = NEMOCLAW_DIR / "blueprints"
SNAPSHOTS_DIR = NEMOCLAW_DIR / "snapshots"
CREDENTIALS_PATH = NEMOCLAW_DIR / "credentials.json"
SANDBOXES_REGISTRY_PATH = NEMOCLAW_DIR / "sandboxes.json"

# ---------------------------------------------------------------------------
# Endpoint types
# ---------------------------------------------------------------------------

EndpointType = Literal["build", "ncp", "nim-local", "vllm", "ollama", "custom"]

# ---------------------------------------------------------------------------
# Production service defaults
# ---------------------------------------------------------------------------

DEFAULT_LLM_BASE_URL = "http://69.48.159.8:30005/v1"
DEFAULT_LLM_MODEL = "qwen3-235b"
DEFAULT_EMBEDDING_BASE_URL = "http://69.48.159.8:30007/v1"
DEFAULT_EMBEDDING_MODEL = "Nexus_Embedding_Model_seq_8192_embd_1024"

# ---------------------------------------------------------------------------
# Plugin config (mirrors NemoClawConfig from index.ts:139-144)
# ---------------------------------------------------------------------------


class NemoClawConfig(BaseModel):
    """Plugin-level configuration."""

    blueprint_version: str = "latest"
    blueprint_registry: str = "ghcr.io/nvidia/nemoclaw-blueprint"
    sandbox_name: str = "openclaw"
    inference_provider: str = "nvidia"


DEFAULT_PLUGIN_CONFIG = NemoClawConfig()

# ---------------------------------------------------------------------------
# Onboard config (mirrors NemoClawOnboardConfig from onboard/config.ts:11-19)
# ---------------------------------------------------------------------------


class NemoClawOnboardConfig(BaseModel):
    """Inference onboarding configuration."""

    endpoint_type: EndpointType = "build"
    endpoint_url: str = "https://integrate.api.nvidia.com/v1"
    ncp_partner: str | None = None
    model: str = "nvidia/nemotron-3-super-120b-a12b"
    profile: str = "default"
    credential_env: str = "NVIDIA_API_KEY"
    onboarded_at: str = ""


# ---------------------------------------------------------------------------
# State (mirrors NemoClawState from blueprint/state.ts:9-18)
# ---------------------------------------------------------------------------


class NemoClawState(BaseModel):
    """Persistent plugin state."""

    last_run_id: str | None = None
    last_action: str | None = None
    blueprint_version: str | None = None
    sandbox_name: str | None = None
    migration_snapshot: str | None = None
    host_backup_path: str | None = None
    created_at: str | None = None
    updated_at: str = ""


# ---------------------------------------------------------------------------
# Sandbox status models
# ---------------------------------------------------------------------------


class SandboxStatus(BaseModel):
    """Sandbox health status."""

    name: str = "openclaw"
    running: bool = False
    uptime: str | None = None
    inside_sandbox: bool = False


class InferenceStatus(BaseModel):
    """Inference provider status."""

    configured: bool = False
    provider: str | None = None
    model: str | None = None
    endpoint: str | None = None
    inside_sandbox: bool = False


# ---------------------------------------------------------------------------
# Model provider entries (mirrors index.ts model catalog)
# ---------------------------------------------------------------------------


class ModelEntry(BaseModel):
    """A model entry in the provider catalog."""

    id: str
    label: str
    context_window: int = 131072
    max_output: int = 4096


NVIDIA_MODELS = [
    ModelEntry(
        id="nvidia/nemotron-3-super-120b-a12b",
        label="Nemotron 3 Super 120B (March 2026)",
        max_output=8192,
    ),
    ModelEntry(
        id="nvidia/llama-3.1-nemotron-ultra-253b-v1",
        label="Nemotron Ultra 253B",
    ),
    ModelEntry(
        id="nvidia/llama-3.3-nemotron-super-49b-v1.5",
        label="Nemotron Super 49B v1.5",
    ),
    ModelEntry(
        id="nvidia/nemotron-3-nano-30b-a3b",
        label="Nemotron 3 Nano 30B",
    ),
]

# ---------------------------------------------------------------------------
# Blueprint profile defaults (from blueprint.yaml)
# ---------------------------------------------------------------------------

DEFAULT_SANDBOX_IMAGE = "ghcr.io/nvidia/openshell-community/sandboxes/openclaw:latest"
DEFAULT_FORWARD_PORTS = [18789]

ENDPOINT_URL_MAP: dict[EndpointType, str] = {
    "build": "https://integrate.api.nvidia.com/v1",
    "ncp": "",  # dynamic, user-provided
    "nim-local": "http://nim-service.local:8000/v1",
    "vllm": "http://host.openshell.internal:8000/v1",
    "ollama": "http://host.openshell.internal:11434/v1",
    "custom": "",
}

CREDENTIAL_ENV_MAP: dict[EndpointType, str] = {
    "build": "NVIDIA_API_KEY",
    "ncp": "NVIDIA_API_KEY",
    "nim-local": "NIM_API_KEY",
    "vllm": "OPENAI_API_KEY",
    "ollama": "OPENAI_API_KEY",
    "custom": "NVIDIA_API_KEY",
}

# ---------------------------------------------------------------------------
# Policy presets
# ---------------------------------------------------------------------------

POLICY_PRESETS = [
    "docker",
    "telegram",
    "huggingface",
    "outlook",
    "jira",
    "discord",
    "slack",
    "pypi",
    "npm",
]
