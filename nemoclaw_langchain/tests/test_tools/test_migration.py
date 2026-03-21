# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for migration tools."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestDetectHostOpenclaw:
    """Tests for the detect_host_openclaw tool."""

    def test_detect_exists(self, tmp_path):
        """Should detect existing OpenClaw installation."""
        openclaw_dir = tmp_path / ".openclaw"
        openclaw_dir.mkdir()
        (openclaw_dir / "config.json").write_text("{}")
        (openclaw_dir / "workspace").mkdir()

        with patch("nemoclaw_langchain.tools.migration.Path.home", return_value=tmp_path):
            from nemoclaw_langchain.tools.migration import detect_host_openclaw

            result = detect_host_openclaw.invoke({})
            parsed = json.loads(result)
            assert parsed["exists"] is True
            assert parsed["state_dir"] is not None

    def test_detect_missing(self, tmp_path):
        """Should report no installation when ~/.openclaw is absent."""
        with patch("nemoclaw_langchain.tools.migration.Path.home", return_value=tmp_path):
            from nemoclaw_langchain.tools.migration import detect_host_openclaw

            result = detect_host_openclaw.invoke({})
            parsed = json.loads(result)
            assert parsed["exists"] is False


class TestCreateMigrationSnapshot:
    """Tests for the create_migration_snapshot tool."""

    def test_snapshot_success(self, tmp_path):
        """Should create snapshot with manifest."""
        openclaw_dir = tmp_path / ".openclaw"
        openclaw_dir.mkdir()
        (openclaw_dir / "config.json").write_text('{"test": true}')
        snapshots_dir = tmp_path / "snapshots"

        with (
            patch("nemoclaw_langchain.tools.migration.Path.home", return_value=tmp_path),
            patch("nemoclaw_langchain.tools.migration.SNAPSHOTS_DIR", snapshots_dir),
        ):
            from nemoclaw_langchain.tools.migration import create_migration_snapshot

            result = create_migration_snapshot.invoke({"snapshot_name": "test-snap"})
            parsed = json.loads(result)
            assert parsed["success"] is True
            assert "test-snap" in parsed["snapshot_path"]
            assert parsed["file_count"] > 0

    def test_snapshot_no_openclaw(self, tmp_path):
        """Should fail when no OpenClaw installation exists."""
        with patch("nemoclaw_langchain.tools.migration.Path.home", return_value=tmp_path):
            from nemoclaw_langchain.tools.migration import create_migration_snapshot

            result = create_migration_snapshot.invoke({})
            parsed = json.loads(result)
            assert parsed["success"] is False


class TestRollbackMigration:
    """Tests for the rollback_migration tool."""

    def test_rollback_requires_confirmation(self, tmp_path):
        """Should require confirmation before rollback."""
        from nemoclaw_langchain.tools.migration import rollback_migration

        result = rollback_migration.invoke({
            "snapshot_path": str(tmp_path),
            "confirm": False,
        })
        parsed = json.loads(result)
        assert parsed["requires_confirmation"] is True
        assert parsed["success"] is False

    def test_rollback_no_snapshot(self, tmp_path):
        """Should fail when snapshot directory doesn't contain openclaw dir."""
        from nemoclaw_langchain.tools.migration import rollback_migration

        result = rollback_migration.invoke({
            "snapshot_path": str(tmp_path),
            "confirm": True,
        })
        parsed = json.loads(result)
        assert parsed["success"] is False
        assert "not found" in parsed["error"].lower()

    def test_rollback_success(self, tmp_path):
        """Should restore from snapshot successfully."""
        # Create snapshot with openclaw data
        snapshot = tmp_path / "snapshot"
        openclaw_snap = snapshot / "openclaw"
        openclaw_snap.mkdir(parents=True)
        (openclaw_snap / "config.json").write_text('{"restored": true}')

        restore_target = tmp_path / "home"
        restore_target.mkdir()

        with (
            patch("nemoclaw_langchain.tools.migration.Path.home", return_value=restore_target),
            patch("nemoclaw_langchain.tools.migration._run_cmd") as mock_run,
        ):
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

            from nemoclaw_langchain.tools.migration import rollback_migration

            result = rollback_migration.invoke({
                "snapshot_path": str(snapshot),
                "sandbox_name": "openclaw",
                "confirm": True,
            })
            parsed = json.loads(result)
            assert parsed["success"] is True
            assert len(parsed["steps"]) > 0
