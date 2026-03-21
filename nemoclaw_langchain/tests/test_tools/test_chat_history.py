# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for chat history and session management tools."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from nemoclaw_langchain.tools import chat_history


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Redirect chat logs to tmp dir and clear in-memory sessions."""
    monkeypatch.setattr(chat_history, "CHAT_LOGS_DIR", tmp_path / "chat_logs")
    monkeypatch.setattr(chat_history, "SUMMARIES_DIR", tmp_path / "summaries")
    chat_history._active_sessions.clear()


class TestCreateSession:
    def test_create_with_custom_id(self):
        result = json.loads(chat_history.create_session.invoke({"session_id": "tg-12345"}))
        assert result["session_id"] == "tg-12345"
        assert "created_at" in result

    def test_create_auto_id(self):
        result = json.loads(chat_history.create_session.invoke({}))
        assert result["session_id"].startswith("session-")

    def test_session_log_file_created(self, tmp_path):
        chat_history.create_session.invoke({"session_id": "test-sess"})
        log_file = tmp_path / "chat_logs" / "test-sess.jsonl"
        assert log_file.exists()


class TestAppendMessage:
    def test_append_and_count(self):
        chat_history.create_session.invoke({"session_id": "s1"})
        result = json.loads(chat_history.append_message.invoke({
            "session_id": "s1", "role": "user", "content": "Hello",
        }))
        assert result["appended"] is True
        assert result["index"] == 1

        result2 = json.loads(chat_history.append_message.invoke({
            "session_id": "s1", "role": "assistant", "content": "Hi!",
        }))
        assert result2["index"] == 2

    def test_append_creates_session_on_fly(self):
        result = json.loads(chat_history.append_message.invoke({
            "session_id": "new-session", "role": "user", "content": "test",
        }))
        assert result["appended"] is True


class TestGetSessionHistory:
    def test_retrieve_messages(self):
        chat_history.create_session.invoke({"session_id": "h1"})
        for i in range(5):
            chat_history.append_message.invoke({
                "session_id": "h1", "role": "user", "content": f"msg-{i}",
            })

        result = json.loads(chat_history.get_session_history.invoke({"session_id": "h1"}))
        assert result["total"] == 5
        assert len(result["messages"]) == 5

    def test_last_n_limit(self):
        chat_history.create_session.invoke({"session_id": "h2"})
        for i in range(10):
            chat_history.append_message.invoke({
                "session_id": "h2", "role": "user", "content": f"msg-{i}",
            })

        result = json.loads(chat_history.get_session_history.invoke({
            "session_id": "h2", "last_n": 3,
        }))
        assert result["returned"] == 3
        assert result["total"] == 10

    def test_nonexistent_session(self):
        result = json.loads(chat_history.get_session_history.invoke({"session_id": "nope"}))
        assert result["messages"] == []


class TestListSessions:
    def test_empty(self):
        result = json.loads(chat_history.list_sessions.invoke({}))
        assert result["total"] == 0

    def test_lists_created_sessions(self):
        chat_history.create_session.invoke({"session_id": "a"})
        chat_history.create_session.invoke({"session_id": "b"})
        chat_history.append_message.invoke({"session_id": "a", "role": "user", "content": "hi"})

        result = json.loads(chat_history.list_sessions.invoke({}))
        assert result["total"] == 2


class TestResetSession:
    def test_reset_archives_log(self, tmp_path):
        chat_history.create_session.invoke({"session_id": "r1"})
        chat_history.append_message.invoke({"session_id": "r1", "role": "user", "content": "test"})

        result = json.loads(chat_history.reset_session.invoke({"session_id": "r1"}))
        assert result["reset"] is True
        assert result["archived_as"] is not None

        # Original file should no longer exist
        log_file = tmp_path / "chat_logs" / "r1.jsonl"
        assert not log_file.exists()

    def test_reset_nonexistent(self):
        result = json.loads(chat_history.reset_session.invoke({"session_id": "ghost"}))
        assert result["reset"] is True
        assert result["archived_as"] is None


class TestSummarizeSession:
    def test_summarize_with_mock_llm(self):
        chat_history.create_session.invoke({"session_id": "sum1"})
        chat_history.append_message.invoke({"session_id": "sum1", "role": "user", "content": "How do I create a sandbox?"})
        chat_history.append_message.invoke({"session_id": "sum1", "role": "assistant", "content": "Use the launch command."})

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(content="- User asked about sandbox creation\n- Advised to use launch command")

        with patch("nemoclaw_langchain.models.get_llm", return_value=mock_llm):
            result = json.loads(chat_history.summarize_session.invoke({"session_id": "sum1"}))

        assert result["session_id"] == "sum1"
        assert "sandbox" in result["summary"].lower()
        assert result["message_count"] == 2

    def test_summarize_no_messages(self):
        chat_history.create_session.invoke({"session_id": "empty"})
        result = json.loads(chat_history.summarize_session.invoke({"session_id": "empty"}))
        assert "error" in result


class TestChunkMessage:
    def test_short_message(self):
        result = json.loads(chat_history.chunk_message.invoke({"text": "hello"}))
        assert result["count"] == 1

    def test_long_message(self):
        text = "x" * 10000
        result = json.loads(chat_history.chunk_message.invoke({"text": text}))
        assert result["count"] == 3  # 10000 / 4000 = 2.5 → 3 chunks

    def test_custom_length(self):
        text = "x" * 100
        result = json.loads(chat_history.chunk_message.invoke({"text": text, "max_length": 30}))
        assert result["count"] == 4  # 100 / 30 = 3.33 → 4 chunks
