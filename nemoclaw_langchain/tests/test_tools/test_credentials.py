# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for credential management tools."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from nemoclaw_langchain.tools.credentials import mask_credential


class TestMaskCredential:
    def test_nvidia_key(self):
        assert mask_credential("nvapi-abc123xyz789") == "nvapi-****z789"

    def test_short_key(self):
        assert mask_credential("abc") == "****"

    def test_empty(self):
        assert mask_credential("") == "<empty>"

    def test_generic_key(self):
        assert mask_credential("sk-abcdefghij") == "****ghij"


class TestGetCredential:
    def test_from_env(self):
        from nemoclaw_langchain.tools.credentials import get_credential

        with patch.dict(os.environ, {"NVIDIA_API_KEY": "nvapi-test123456"}):
            result = json.loads(get_credential.invoke({"env_name": "NVIDIA_API_KEY"}))
        assert result["found"] is True
        assert result["source"] == "environment"

    def test_from_file(self, tmp_path):
        from nemoclaw_langchain.tools.credentials import get_credential

        cred_file = tmp_path / "credentials.json"
        cred_file.write_text(json.dumps({"GITHUB_TOKEN": "ghp_abc123"}))

        with patch("nemoclaw_langchain.tools.credentials.CREDENTIALS_PATH", cred_file), \
             patch.dict(os.environ, {}, clear=True):
            # Remove env var if set
            os.environ.pop("GITHUB_TOKEN", None)
            result = json.loads(get_credential.invoke({"env_name": "GITHUB_TOKEN"}))
        assert result["found"] is True
        assert result["source"] == "credentials_file"

    def test_not_found(self):
        from nemoclaw_langchain.tools.credentials import get_credential

        with patch("nemoclaw_langchain.tools.credentials.CREDENTIALS_PATH", Path("/nonexistent")), \
             patch.dict(os.environ, {}, clear=True):
            os.environ.pop("NONEXISTENT_KEY", None)
            result = json.loads(get_credential.invoke({"env_name": "NONEXISTENT_KEY"}))
        assert result["found"] is False


class TestSaveCredential:
    def test_save_and_permissions(self, tmp_path):
        from nemoclaw_langchain.tools.credentials import save_credential

        cred_file = tmp_path / "credentials.json"
        with patch("nemoclaw_langchain.tools.credentials.CREDENTIALS_PATH", cred_file):
            result = json.loads(save_credential.invoke({
                "env_name": "NVIDIA_API_KEY",
                "value": "nvapi-test999",
            }))
        assert result["saved"] is True
        # Verify file written
        stored = json.loads(cred_file.read_text())
        assert stored["NVIDIA_API_KEY"] == "nvapi-test999"


class TestValidateCredentialFormat:
    def test_valid_nvidia(self):
        from nemoclaw_langchain.tools.credentials import validate_credential_format

        result = json.loads(validate_credential_format.invoke({
            "env_name": "NVIDIA_API_KEY",
            "value": "nvapi-abc123",
        }))
        assert result["valid"] is True

    def test_invalid_nvidia(self):
        from nemoclaw_langchain.tools.credentials import validate_credential_format

        result = json.loads(validate_credential_format.invoke({
            "env_name": "NVIDIA_API_KEY",
            "value": "wrong-prefix",
        }))
        assert result["valid"] is False

    def test_empty(self):
        from nemoclaw_langchain.tools.credentials import validate_credential_format

        result = json.loads(validate_credential_format.invoke({
            "env_name": "NVIDIA_API_KEY",
            "value": "",
        }))
        assert result["valid"] is False


class TestWriteAuthProfile:
    def test_creates_profile(self, tmp_path):
        from nemoclaw_langchain.tools.credentials import write_auth_profile

        with patch.dict(os.environ, {"NVIDIA_API_KEY": "nvapi-testkey"}), \
             patch("nemoclaw_langchain.tools.credentials.Path.home", return_value=tmp_path):
            result = json.loads(write_auth_profile.invoke({}))
        assert result["success"] is True
        profile_path = Path(result["path"])
        assert profile_path.exists()
        profile = json.loads(profile_path.read_text())
        assert "nvidia:manual" in profile
