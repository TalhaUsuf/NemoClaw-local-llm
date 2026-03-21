# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for blueprint execution tools."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest


class TestBlueprintPlan:
    def test_plan_success(self):
        from nemoclaw_langchain.tools.blueprint import blueprint_plan

        with patch("nemoclaw_langchain.tools.blueprint._find_blueprint_path") as mock_find, \
             patch("subprocess.run") as mock_run:
            mock_find.return_value = MagicMock()
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="RUN_ID:nc-20260321-120000-abc123\nPROGRESS:100:Plan complete\n{\"plan\": \"ok\"}",
                stderr="",
            )
            result = json.loads(blueprint_plan.invoke({"profile": "default"}))

        assert result["success"] is True
        assert result["run_id"] == "nc-20260321-120000-abc123"
        assert len(result["progress"]) == 1

    def test_plan_no_blueprint(self):
        from nemoclaw_langchain.tools.blueprint import blueprint_plan

        with patch("nemoclaw_langchain.tools.blueprint._find_blueprint_path", return_value=None):
            result = json.loads(blueprint_plan.invoke({}))

        assert result["success"] is False
        assert "not found" in result["error"]


class TestBlueprintApply:
    def test_apply_success(self):
        from nemoclaw_langchain.tools.blueprint import blueprint_apply

        with patch("nemoclaw_langchain.tools.blueprint._find_blueprint_path") as mock_find, \
             patch("subprocess.run") as mock_run:
            mock_find.return_value = MagicMock()
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="PROGRESS:20:Creating sandbox\nPROGRESS:100:Done\nRUN_ID:nc-test",
                stderr="",
            )
            result = json.loads(blueprint_apply.invoke({"profile": "default"}))

        assert result["success"] is True
        assert result["run_id"] == "nc-test"
        assert len(result["progress"]) == 2


class TestBlueprintStatus:
    def test_status(self):
        from nemoclaw_langchain.tools.blueprint import blueprint_status

        with patch("nemoclaw_langchain.tools.blueprint._find_blueprint_path") as mock_find, \
             patch("subprocess.run") as mock_run:
            mock_find.return_value = MagicMock()
            mock_run.return_value = MagicMock(returncode=0, stdout="{}", stderr="")
            result = json.loads(blueprint_status.invoke({}))

        assert result["success"] is True


class TestBlueprintRollback:
    def test_rollback(self):
        from nemoclaw_langchain.tools.blueprint import blueprint_rollback

        with patch("nemoclaw_langchain.tools.blueprint._find_blueprint_path") as mock_find, \
             patch("subprocess.run") as mock_run:
            mock_find.return_value = MagicMock()
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="PROGRESS:30:Stopping sandbox\nPROGRESS:100:Rolled back",
                stderr="",
            )
            result = json.loads(blueprint_rollback.invoke({"run_id": "nc-test"}))

        assert result["success"] is True
