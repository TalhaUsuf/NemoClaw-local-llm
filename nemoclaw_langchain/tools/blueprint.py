# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blueprint execution tools. Ports blueprint/exec.ts + orchestrator/runner.py.

Executes the blueprint Python runner with plan/apply/status/rollback actions.
Parses RUN_ID and PROGRESS output from the subprocess.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

from langchain_core.tools import tool


def _find_blueprint_path() -> Path | None:
    """Find the blueprint directory."""
    # Check repo-local first
    repo = Path(__file__).parent.parent.parent / "nemoclaw-blueprint"
    if repo.exists() and (repo / "orchestrator" / "runner.py").exists():
        return repo

    # Check cache
    from nemoclaw_langchain.config import BLUEPRINTS_DIR
    if BLUEPRINTS_DIR.exists():
        for d in sorted(BLUEPRINTS_DIR.iterdir(), reverse=True):
            if (d / "orchestrator" / "runner.py").exists():
                return d
    return None


def _exec_runner(
    action: str,
    profile: str = "default",
    *,
    plan_path: str | None = None,
    run_id: str | None = None,
    dry_run: bool = False,
    endpoint_url: str | None = None,
    json_output: bool = True,
    timeout: int = 120,
) -> dict:
    """Execute the blueprint orchestrator/runner.py."""
    bp = _find_blueprint_path()
    if not bp:
        return {"success": False, "error": "Blueprint not found."}

    runner = bp / "orchestrator" / "runner.py"
    args = ["python3", str(runner), action, "--profile", profile]

    if json_output:
        args.append("--json")
    if dry_run:
        args.append("--dry-run")
    if plan_path:
        args.extend(["--plan", plan_path])
    if run_id:
        args.extend(["--run-id", run_id])
    if endpoint_url:
        args.extend(["--endpoint-url", endpoint_url])

    env = os.environ.copy()
    env["NEMOCLAW_BLUEPRINT_PATH"] = str(bp)
    env["NEMOCLAW_ACTION"] = action

    try:
        result = subprocess.run(
            args,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout,
            cwd=str(bp),
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"success": False, "error": f"Blueprint {action} timed out after {timeout}s."}

    # Parse RUN_ID from output
    parsed_run_id = None
    for line in result.stdout.splitlines():
        m = re.match(r"RUN_ID:(.+)", line)
        if m:
            parsed_run_id = m.group(1).strip()

    # Parse PROGRESS lines
    progress = []
    for line in result.stdout.splitlines():
        m = re.match(r"PROGRESS:(\d+):(.+)", line)
        if m:
            progress.append({"pct": int(m.group(1)), "label": m.group(2).strip()})

    return {
        "success": result.returncode == 0,
        "action": action,
        "run_id": parsed_run_id,
        "exit_code": result.returncode,
        "output": result.stdout,
        "stderr": result.stderr if result.returncode != 0 else "",
        "progress": progress,
    }


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool
def blueprint_plan(
    profile: str = "default",
    dry_run: bool = False,
    endpoint_url: str | None = None,
) -> str:
    """Plan a blueprint deployment. Validates config and generates a deployment plan.

    Args:
        profile: Blueprint profile (default, ncp, nim-local, vllm).
        dry_run: If True, show what would happen without executing.
        endpoint_url: Override endpoint URL (for NCP dynamic endpoints).
    """
    result = _exec_runner("plan", profile, dry_run=dry_run, endpoint_url=endpoint_url)
    return json.dumps(result)


@tool
def blueprint_apply(
    profile: str = "default",
    plan_path: str | None = None,
    endpoint_url: str | None = None,
) -> str:
    """Apply a blueprint deployment. Creates sandbox, configures inference, sets up policies.

    Args:
        profile: Blueprint profile to apply.
        plan_path: Path to a previously generated plan (optional).
        endpoint_url: Override endpoint URL.
    """
    result = _exec_runner("apply", profile, plan_path=plan_path, endpoint_url=endpoint_url, timeout=180)
    return json.dumps(result)


@tool
def blueprint_status(run_id: str | None = None) -> str:
    """Check the status of a blueprint run.

    Args:
        run_id: Specific run ID to check. If None, shows the most recent run.
    """
    result = _exec_runner("status", run_id=run_id)
    return json.dumps(result)


@tool
def blueprint_rollback(run_id: str) -> str:
    """Rollback a blueprint deployment. Stops sandbox, removes it, cleans up state.

    Args:
        run_id: The run ID to rollback.
    """
    result = _exec_runner("rollback", run_id=run_id, timeout=60)
    return json.dumps(result)
