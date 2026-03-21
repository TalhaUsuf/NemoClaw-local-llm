# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for sandbox registry tools."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest


class TestSandboxRegistry:
    @pytest.fixture(autouse=True)
    def setup_registry(self, tmp_path):
        reg_file = tmp_path / "sandboxes.json"
        with patch("nemoclaw_langchain.tools.registry.SANDBOXES_REGISTRY_PATH", reg_file):
            self.reg_file = reg_file
            yield

    def test_register_and_list(self):
        from nemoclaw_langchain.tools.registry import list_registered_sandboxes, register_sandbox

        result = json.loads(register_sandbox.invoke({
            "name": "test-box",
            "model": "nvidia/nemotron-3-nano-30b-a3b",
            "provider": "nvidia-nim",
            "gpu_enabled": True,
        }))
        assert result["registered"] is True

        listing = json.loads(list_registered_sandboxes.invoke({}))
        assert listing["total"] == 1
        assert listing["sandboxes"][0]["name"] == "test-box"
        assert listing["sandboxes"][0]["is_default"] is True

    def test_update_sandbox(self):
        from nemoclaw_langchain.tools.registry import register_sandbox, update_sandbox_registry

        register_sandbox.invoke({"name": "box1"})
        result = json.loads(update_sandbox_registry.invoke({
            "name": "box1",
            "model": "new-model",
            "add_policy": "slack",
        }))
        assert result["updated"] is True
        assert result["entry"]["model"] == "new-model"
        assert "slack" in result["entry"]["policies"]

    def test_remove_sandbox(self):
        from nemoclaw_langchain.tools.registry import (
            list_registered_sandboxes,
            register_sandbox,
            remove_sandbox_from_registry,
        )

        register_sandbox.invoke({"name": "to-remove"})
        result = json.loads(remove_sandbox_from_registry.invoke({"name": "to-remove"}))
        assert result["removed"] is True

        listing = json.loads(list_registered_sandboxes.invoke({}))
        assert listing["total"] == 0

    def test_get_sandbox(self):
        from nemoclaw_langchain.tools.registry import get_registered_sandbox, register_sandbox

        register_sandbox.invoke({"name": "find-me", "model": "test-model"})
        result = json.loads(get_registered_sandbox.invoke({"name": "find-me"}))
        assert result["found"] is True
        assert result["model"] == "test-model"

    def test_get_nonexistent(self):
        from nemoclaw_langchain.tools.registry import get_registered_sandbox

        result = json.loads(get_registered_sandbox.invoke({"name": "ghost"}))
        assert result["found"] is False
