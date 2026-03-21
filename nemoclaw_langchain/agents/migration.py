# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration agent for host-to-sandbox migration and rollback."""

from __future__ import annotations

from langchain.agents import create_agent

from nemoclaw_langchain.middleware.logging_mw import LoggingMiddleware, log_tool_execution
from nemoclaw_langchain.middleware.safety import SafetyMiddleware
from nemoclaw_langchain.models import get_llm
from nemoclaw_langchain.tools.migration import (
    apply_migration,
    create_migration_snapshot,
    detect_host_openclaw,
    rollback_migration,
)
from nemoclaw_langchain.tools.state import (
    clear_nemoclaw_state,
    get_blueprint_state,
    save_blueprint_state,
)

MIGRATION_SYSTEM_PROMPT = """\
You are the Migration Agent for NemoClaw.
You handle migrating host OpenClaw installations into OpenShell sandboxes,
and rolling back (ejecting) from sandboxes to restore host installations.

Migration workflow:
1. Detect host OpenClaw installation (check ~/.openclaw exists)
2. Validate it exists and has the expected structure
3. Create migration snapshot (backup) for rollback
4. Apply migration: package state, create sandbox, sync, verify
5. Save state with migration snapshot path

Eject (rollback) workflow:
1. Load current NemoClaw state
2. Verify migration snapshot exists
3. Rollback: restore host state from snapshot
4. Clear NemoClaw state

IMPORTANT: Both migration and rollback are destructive operations.
- Migration modifies sandbox state
- Rollback restores host state from snapshot and removes the sandbox
Always verify snapshots exist before attempting rollback.
Report each step's result to the user.
"""


def create_migration_agent(llm=None):
    """Create the migration agent."""
    if llm is None:
        llm = get_llm()

    return create_agent(
        model=llm,
        tools=[
            detect_host_openclaw,
            create_migration_snapshot,
            apply_migration,
            rollback_migration,
            get_blueprint_state,
            save_blueprint_state,
            clear_nemoclaw_state,
        ],
        system_prompt=MIGRATION_SYSTEM_PROMPT,
        name="migration_agent",
        middleware=[LoggingMiddleware(), SafetyMiddleware(), log_tool_execution],
    )
