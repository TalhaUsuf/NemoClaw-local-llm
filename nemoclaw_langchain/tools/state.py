# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""State management tools for LangChain agents."""

from __future__ import annotations

from langchain_core.tools import tool

from nemoclaw_langchain.config import NemoClawOnboardConfig, NemoClawState
from nemoclaw_langchain.state.manager import get_state_manager


@tool
def get_blueprint_state() -> str:
    """Get the current NemoClaw plugin state including last action, run ID, blueprint version, and sandbox name."""
    mgr = get_state_manager()
    state = mgr.load_state()
    return state.model_dump_json(indent=2)


@tool
def save_blueprint_state(
    last_run_id: str | None = None,
    last_action: str | None = None,
    blueprint_version: str | None = None,
    sandbox_name: str | None = None,
    migration_snapshot: str | None = None,
    host_backup_path: str | None = None,
) -> str:
    """Save or update the NemoClaw plugin state. Only provided fields are updated; None fields are left unchanged."""
    mgr = get_state_manager()
    state = mgr.load_state()
    if last_run_id is not None:
        state.last_run_id = last_run_id
    if last_action is not None:
        state.last_action = last_action
    if blueprint_version is not None:
        state.blueprint_version = blueprint_version
    if sandbox_name is not None:
        state.sandbox_name = sandbox_name
    if migration_snapshot is not None:
        state.migration_snapshot = migration_snapshot
    if host_backup_path is not None:
        state.host_backup_path = host_backup_path
    mgr.save_state(state)
    return "State saved successfully."


@tool
def clear_nemoclaw_state() -> str:
    """Clear (reset) the NemoClaw plugin state to blank defaults."""
    mgr = get_state_manager()
    mgr.clear_state()
    return "State cleared."


@tool
def get_onboard_config() -> str:
    """Get the current inference onboarding configuration (endpoint, model, credentials)."""
    mgr = get_state_manager()
    config = mgr.load_onboard_config()
    if config is None:
        return "No onboard configuration found. Run onboarding to configure inference."
    return config.model_dump_json(indent=2)


@tool
def save_onboard_config(
    endpoint_type: str = "build",
    endpoint_url: str = "https://integrate.api.nvidia.com/v1",
    model: str = "nvidia/nemotron-3-super-120b-a12b",
    profile: str = "default",
    credential_env: str = "NVIDIA_API_KEY",
    ncp_partner: str | None = None,
) -> str:
    """Save inference onboarding configuration."""
    from datetime import UTC, datetime

    mgr = get_state_manager()
    config = NemoClawOnboardConfig(
        endpoint_type=endpoint_type,  # type: ignore[arg-type]
        endpoint_url=endpoint_url,
        ncp_partner=ncp_partner,
        model=model,
        profile=profile,
        credential_env=credential_env,
        onboarded_at=datetime.now(UTC).isoformat(),
    )
    mgr.save_onboard_config(config)
    return f"Onboard configuration saved: {endpoint_type} -> {model} @ {endpoint_url}"
