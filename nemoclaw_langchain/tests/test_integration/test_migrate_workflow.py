# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Integration tests for the migration workflow."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from nemoclaw_langchain.state.manager import StateManager


class TestMigrateWorkflow:
    """Integration tests for the complete migration workflow."""

    def test_detect_and_snapshot(self, tmp_path):
        """Detect host OpenClaw -> create snapshot -> verify."""
        # Setup: create fake ~/.openclaw
        openclaw_dir = tmp_path / ".openclaw"
        openclaw_dir.mkdir()
        (openclaw_dir / "config.json").write_text('{"version": "2026.3.11"}')
        (openclaw_dir / "workspace").mkdir()

        snapshots_dir = tmp_path / "snapshots"

        # Step 1: Detect
        with patch("nemoclaw_langchain.tools.migration.Path.home", return_value=tmp_path):
            from nemoclaw_langchain.tools.migration import detect_host_openclaw

            detect_result = detect_host_openclaw.invoke({})
            parsed = json.loads(detect_result)
            assert parsed["exists"] is True

        # Step 2: Create snapshot
        with (
            patch("nemoclaw_langchain.tools.migration.Path.home", return_value=tmp_path),
            patch("nemoclaw_langchain.tools.migration.SNAPSHOTS_DIR", snapshots_dir),
        ):
            from nemoclaw_langchain.tools.migration import create_migration_snapshot

            snap_result = create_migration_snapshot.invoke({"snapshot_name": "test-migration"})
            snap_parsed = json.loads(snap_result)
            assert snap_parsed["success"] is True
            assert snap_parsed["file_count"] > 0

            # Verify snapshot on disk
            snapshot_path = Path(snap_parsed["snapshot_path"])
            assert (snapshot_path / "manifest.json").exists()
            assert (snapshot_path / "openclaw" / "config.json").exists()


class TestMigrateDryRun:
    """Integration tests for migration dry run."""

    def test_dry_run_does_not_modify(self, tmp_path):
        """Dry run should report steps without modifying state."""
        openclaw_dir = tmp_path / ".openclaw"
        openclaw_dir.mkdir()
        (openclaw_dir / "config.json").write_text("{}")

        with patch("nemoclaw_langchain.tools.migration.Path.home", return_value=tmp_path):
            from nemoclaw_langchain.tools.migration import apply_migration

            result = apply_migration.invoke({
                "sandbox_name": "openclaw",
                "dry_run": True,
            })
            parsed = json.loads(result)
            assert parsed["dry_run"] is True
            assert parsed["success"] is True
            assert any("DRY RUN" in s for s in parsed["steps"])
