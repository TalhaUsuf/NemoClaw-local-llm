# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OpenClaw config generation tools."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest


class TestGenerateOpenclawConfig:
    def test_creates_config(self, tmp_path):
        from nemoclaw_langchain.tools.openclaw_config import generate_openclaw_config

        with patch("nemoclaw_langchain.tools.openclaw_config.Path.home", return_value=tmp_path):
            result = json.loads(generate_openclaw_config.invoke({
                "model": "nvidia/nemotron-3-nano-30b-a3b",
            }))

        assert result["written"] is True
        config_file = Path(result["path"])
        assert config_file.exists()

        config = json.loads(config_file.read_text())
        assert config["agents"]["defaults"]["model"]["primary"] == "nvidia/nemotron-3-nano-30b-a3b"
        assert config["gateway"]["mode"] == "local"
        assert config["gateway"]["auth"]["allowInsecureAuth"] is True

    def test_preserves_existing_fields(self, tmp_path):
        from nemoclaw_langchain.tools.openclaw_config import generate_openclaw_config

        config_dir = tmp_path / ".openclaw"
        config_dir.mkdir()
        config_path = config_dir / "openclaw.json"
        config_path.write_text(json.dumps({"custom_field": "keep_me"}))

        with patch("nemoclaw_langchain.tools.openclaw_config.Path.home", return_value=tmp_path):
            generate_openclaw_config.invoke({})

        config = json.loads(config_path.read_text())
        assert config["custom_field"] == "keep_me"
        assert "gateway" in config


class TestGetOpenclawConfig:
    def test_config_exists(self, tmp_path):
        from nemoclaw_langchain.tools.openclaw_config import get_openclaw_config

        config_dir = tmp_path / ".openclaw"
        config_dir.mkdir()
        (config_dir / "openclaw.json").write_text(json.dumps({"test": True}))

        with patch("nemoclaw_langchain.tools.openclaw_config.Path.home", return_value=tmp_path):
            result = json.loads(get_openclaw_config.invoke({}))

        assert result["exists"] is True
        assert result["config"]["test"] is True

    def test_config_missing(self, tmp_path):
        from nemoclaw_langchain.tools.openclaw_config import get_openclaw_config

        with patch("nemoclaw_langchain.tools.openclaw_config.Path.home", return_value=tmp_path):
            result = json.loads(get_openclaw_config.invoke({}))

        assert result["exists"] is False


class TestGetDashboardUrl:
    def test_with_token(self, tmp_path):
        from nemoclaw_langchain.tools.openclaw_config import get_dashboard_url

        config_dir = tmp_path / ".openclaw"
        config_dir.mkdir()
        (config_dir / "openclaw.json").write_text(json.dumps({
            "gateway": {"auth": {"token": "abc123"}},
        }))

        with patch("nemoclaw_langchain.tools.openclaw_config.Path.home", return_value=tmp_path):
            result = json.loads(get_dashboard_url.invoke({}))

        assert result["has_token"] is True
        assert "abc123" in result["url"]

    def test_without_config(self, tmp_path):
        from nemoclaw_langchain.tools.openclaw_config import get_dashboard_url

        with patch("nemoclaw_langchain.tools.openclaw_config.Path.home", return_value=tmp_path):
            result = json.loads(get_dashboard_url.invoke({}))

        assert result["has_token"] is False
        assert "127.0.0.1:18789" in result["url"]
