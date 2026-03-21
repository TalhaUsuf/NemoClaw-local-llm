# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for policy management tools."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


class TestApplyPolicy:
    """Tests for the apply_policy tool."""

    def test_apply_preset(self, tmp_path):
        """Should apply a preset policy file."""
        presets_dir = tmp_path / "presets"
        presets_dir.mkdir()
        (presets_dir / "slack.yaml").write_text("preset:\n  name: slack\n")

        with (
            patch("nemoclaw_langchain.tools.policy._PRESETS_DIR", presets_dir),
            patch("subprocess.run") as mock_run,
        ):
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")

            from nemoclaw_langchain.tools.policy import apply_policy

            result = apply_policy.invoke({
                "preset_name": "slack",
                "sandbox_name": "openclaw",
            })
            assert "applied" in result.lower()

    def test_apply_unknown_preset(self, tmp_path):
        """Should report error for unknown preset."""
        presets_dir = tmp_path / "presets"
        presets_dir.mkdir()

        with patch("nemoclaw_langchain.tools.policy._PRESETS_DIR", presets_dir):
            from nemoclaw_langchain.tools.policy import apply_policy

            result = apply_policy.invoke({
                "preset_name": "nonexistent",
                "sandbox_name": "openclaw",
            })
            assert "not found" in result.lower()


class TestGetAvailablePresets:
    """Tests for the get_available_presets tool."""

    def test_list_presets(self, tmp_path):
        """Should list available presets with descriptions."""
        presets_dir = tmp_path / "presets"
        presets_dir.mkdir()
        (presets_dir / "docker.yaml").write_text(
            "preset:\n  name: docker\n  description: Docker registry access\n"
        )

        with patch("nemoclaw_langchain.tools.policy._PRESETS_DIR", presets_dir):
            from nemoclaw_langchain.tools.policy import get_available_presets

            result = get_available_presets.invoke({})
            parsed = json.loads(result)
            assert isinstance(parsed, list)
            assert len(parsed) > 0


class TestListPolicies:
    """Tests for the list_policies tool."""

    def test_list_policies_success(self):
        """Should return policy list from openshell."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout='[{"name": "base", "type": "network"}]',
                stderr="",
            )

            from nemoclaw_langchain.tools.policy import list_policies

            result = list_policies.invoke({"sandbox_name": "openclaw"})
            assert "base" in result
