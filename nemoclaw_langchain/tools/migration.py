# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Migration tools for LangChain agents. Ports migrate.ts, eject.ts, migration-state.ts."""

from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.tools import tool

from nemoclaw_langchain.config import NEMOCLAW_DIR, SNAPSHOTS_DIR


def _run_cmd(args: list[str], *, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=False, timeout=timeout)


@tool
def detect_host_openclaw() -> str:
    """Detect whether a host OpenClaw installation exists. Returns JSON with detection results."""
    home = Path.home()
    openclaw_dir = home / ".openclaw"

    if not openclaw_dir.exists():
        return json.dumps({
            "exists": False,
            "state_dir": None,
            "config_path": None,
            "workspace_dir": None,
            "has_extensions": False,
            "has_skills": False,
            "has_hooks": False,
        })

    state_dir = openclaw_dir if openclaw_dir.is_dir() else None
    config_path = openclaw_dir / "config.json" if (openclaw_dir / "config.json").exists() else None
    workspace_dir = openclaw_dir / "workspace" if (openclaw_dir / "workspace").exists() else None
    extensions_dir = openclaw_dir / "extensions"
    skills_dir = openclaw_dir / "skills"
    hooks_dir = openclaw_dir / "hooks"

    return json.dumps({
        "exists": True,
        "state_dir": str(state_dir) if state_dir else None,
        "config_path": str(config_path) if config_path else None,
        "workspace_dir": str(workspace_dir) if workspace_dir else None,
        "has_extensions": extensions_dir.exists() and any(extensions_dir.iterdir()),
        "has_skills": skills_dir.exists() and any(skills_dir.iterdir()),
        "has_hooks": hooks_dir.exists() and any(hooks_dir.iterdir()),
    })


@tool
def create_migration_snapshot(snapshot_name: str | None = None) -> str:
    """Create a snapshot of the host OpenClaw installation for rollback. Returns snapshot path."""
    home = Path.home()
    openclaw_dir = home / ".openclaw"

    if not openclaw_dir.exists():
        return json.dumps({
            "success": False,
            "error": "No OpenClaw installation found at ~/.openclaw",
        })

    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    if not snapshot_name:
        snapshot_name = f"pre-migrate-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
    snapshot_path = SNAPSHOTS_DIR / snapshot_name

    try:
        # Create snapshot directory
        snapshot_path.mkdir(parents=True, exist_ok=True)

        # Copy OpenClaw state
        openclaw_snapshot = snapshot_path / "openclaw"
        shutil.copytree(openclaw_dir, openclaw_snapshot, dirs_exist_ok=True)

        # Write manifest
        manifest = {
            "snapshot_name": snapshot_name,
            "created_at": datetime.now(UTC).isoformat(),
            "source_path": str(openclaw_dir),
            "contents": [
                str(p.relative_to(openclaw_snapshot))
                for p in openclaw_snapshot.rglob("*")
                if p.is_file()
            ],
        }
        (snapshot_path / "manifest.json").write_text(json.dumps(manifest, indent=2))

        return json.dumps({
            "success": True,
            "snapshot_path": str(snapshot_path),
            "file_count": len(manifest["contents"]),
        })

    except Exception as e:
        return json.dumps({"success": False, "error": str(e)})


@tool
def apply_migration(
    sandbox_name: str = "openclaw",
    profile: str = "default",
    dry_run: bool = False,
    skip_backup: bool = False,
) -> str:
    """Migrate the host OpenClaw installation into an OpenShell sandbox. Returns migration result."""
    steps: list[str] = []

    if dry_run:
        steps.append("[DRY RUN] Would perform the following:")

    # Step 1: Detect host OpenClaw
    home = Path.home()
    openclaw_dir = home / ".openclaw"
    if not openclaw_dir.exists():
        return json.dumps({
            "success": False,
            "error": "No OpenClaw installation found at ~/.openclaw",
        })
    steps.append("Detected host OpenClaw installation.")

    # Step 2: Create snapshot
    if not skip_backup and not dry_run:
        snapshot_name = f"pre-migrate-{datetime.now(UTC).strftime('%Y%m%d-%H%M%S')}"
        snapshot_path = SNAPSHOTS_DIR / snapshot_name
        snapshot_path.mkdir(parents=True, exist_ok=True)
        shutil.copytree(openclaw_dir, snapshot_path / "openclaw", dirs_exist_ok=True)
        steps.append(f"Created backup snapshot at {snapshot_path}")
    elif skip_backup:
        steps.append("Skipped backup (--skip-backup).")
        snapshot_path = None

    if dry_run:
        steps.append("Would create sandbox and sync state.")
        return json.dumps({"success": True, "dry_run": True, "steps": steps})

    # Step 3: Create tar archive of state
    archive_path = NEMOCLAW_DIR / "migration" / "state.tar.gz"
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(openclaw_dir, arcname=".openclaw")
    steps.append("Packaged state into archive.")

    # Step 4: Sync archive into sandbox
    sync_result = _run_cmd([
        "openshell", "sandbox", "cp",
        str(archive_path),
        f"{sandbox_name}:/tmp/state.tar.gz",
    ])
    if sync_result.returncode != 0:
        return json.dumps({
            "success": False,
            "error": f"Failed to sync archive: {sync_result.stderr}",
            "steps": steps,
        })
    steps.append("Synced archive into sandbox.")

    # Step 5: Extract inside sandbox
    extract_result = _run_cmd([
        "openshell", "sandbox", "connect", sandbox_name,
        "--", "tar", "-xf", "/tmp/state.tar.gz", "-C", "/sandbox/",
    ])
    if extract_result.returncode != 0:
        steps.append(f"Warning: Extraction may have issues: {extract_result.stderr}")
    else:
        steps.append("Extracted state inside sandbox.")

    # Step 6: Verify
    verify_result = _run_cmd([
        "openshell", "sandbox", "connect", sandbox_name,
        "--", "test", "-d", "/sandbox/.openclaw",
    ])
    if verify_result.returncode == 0:
        steps.append("Verified: /sandbox/.openclaw exists.")
    else:
        steps.append("Warning: Verification check failed.")

    return json.dumps({
        "success": True,
        "snapshot_path": str(snapshot_path) if not skip_backup else None,
        "steps": steps,
    })


@tool
def rollback_migration(
    snapshot_path: str,
    sandbox_name: str = "openclaw",
    confirm: bool = False,
) -> str:
    """Rollback a migration by restoring the host OpenClaw from a snapshot. Requires confirmation."""
    if not confirm:
        return json.dumps({
            "success": False,
            "requires_confirmation": True,
            "message": (
                "Eject will:\n"
                "  1. Stop the OpenShell sandbox\n"
                "  2. Rollback blueprint state\n"
                f"  3. Restore ~/.openclaw from snapshot: {snapshot_path}\n"
                "  4. Clear NemoClaw state\n\n"
                "Set confirm=True to proceed."
            ),
        })

    sp = Path(snapshot_path)
    openclaw_snapshot = sp / "openclaw"

    if not openclaw_snapshot.exists():
        return json.dumps({
            "success": False,
            "error": f"Snapshot directory not found: {openclaw_snapshot}",
        })

    steps: list[str] = []

    # Step 1: Stop sandbox
    _run_cmd(["openshell", "sandbox", "stop", sandbox_name])
    steps.append(f"Stopped sandbox '{sandbox_name}'.")

    # Step 2: Restore host state
    home = Path.home()
    openclaw_dir = home / ".openclaw"
    try:
        if openclaw_dir.exists():
            shutil.rmtree(openclaw_dir)
        shutil.copytree(openclaw_snapshot, openclaw_dir)
        steps.append("Restored ~/.openclaw from snapshot.")
    except Exception as e:
        return json.dumps({
            "success": False,
            "error": f"Failed to restore: {e}",
            "steps": steps,
        })

    # Step 3: Remove sandbox
    _run_cmd(["openshell", "sandbox", "remove", sandbox_name])
    steps.append(f"Removed sandbox '{sandbox_name}'.")

    return json.dumps({"success": True, "steps": steps})
