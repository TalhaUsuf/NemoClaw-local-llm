# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chat history, session management, and periodic summarization tools.

Fills the gap for:
  - Persistent chat session logging (conversation logs to disk)
  - Session management (create, resume, list, reset)
  - Periodic conversation summarization via LLM
  - Message formatting (markdown, code blocks, chunking)

Mirrors behaviour from:
  - telegram-bridge.js: activeSessions Map, /reset command, message chunking
  - nemoclaw-start.sh: session-id tracking (tg-<chatId>)
  - blueprint/state.ts: session state persistence
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from nemoclaw_langchain.config import NEMOCLAW_DIR

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

CHAT_LOGS_DIR = NEMOCLAW_DIR / "chat_logs"
SUMMARIES_DIR = NEMOCLAW_DIR / "summaries"

# In-memory session state (mirrors telegram-bridge.js activeSessions Map)
_active_sessions: dict[str, dict[str, Any]] = {}


def _ensure_dirs() -> None:
    CHAT_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)


def _session_log_path(session_id: str) -> Path:
    """Get the log file path for a session."""
    safe_id = session_id.replace("/", "_").replace("..", "_")
    return CHAT_LOGS_DIR / f"{safe_id}.jsonl"


def _summary_path(session_id: str) -> Path:
    safe_id = session_id.replace("/", "_").replace("..", "_")
    return SUMMARIES_DIR / f"{safe_id}_summary.json"


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@tool
def create_session(session_id: str | None = None, metadata: str | None = None) -> str:
    """Create a new chat session with optional metadata.

    If no session_id is provided, one is generated from timestamp.
    Returns JSON with the session_id and creation time.

    Args:
        session_id: Custom session identifier (e.g. 'tg-12345' for Telegram).
        metadata: Optional JSON metadata to attach to the session.
    """
    _ensure_dirs()
    if not session_id:
        session_id = f"session-{int(time.time())}"

    now = datetime.now(UTC).isoformat()
    _active_sessions[session_id] = {
        "session_id": session_id,
        "created_at": now,
        "message_count": 0,
        "last_activity": now,
        "metadata": json.loads(metadata) if metadata else {},
    }

    # Write session header to log file
    log_path = _session_log_path(session_id)
    entry = {
        "type": "session_start",
        "session_id": session_id,
        "timestamp": now,
        "metadata": _active_sessions[session_id]["metadata"],
    }
    with log_path.open("a") as f:
        f.write(json.dumps(entry) + "\n")

    return json.dumps({"session_id": session_id, "created_at": now})


@tool
def append_message(
    session_id: str,
    role: str,
    content: str,
) -> str:
    """Append a message to a chat session's persistent log.

    Messages are stored as JSONL (one JSON object per line) for efficient streaming.
    Also updates the in-memory session state.

    Args:
        session_id: Session to append to.
        role: Message role ('user', 'assistant', 'system', 'tool').
        content: Message content text.
    """
    _ensure_dirs()
    now = datetime.now(UTC).isoformat()

    # Update in-memory state
    if session_id not in _active_sessions:
        _active_sessions[session_id] = {
            "session_id": session_id,
            "created_at": now,
            "message_count": 0,
            "last_activity": now,
            "metadata": {},
        }

    session = _active_sessions[session_id]
    session["message_count"] += 1
    session["last_activity"] = now

    # Persist to JSONL log
    entry = {
        "type": "message",
        "session_id": session_id,
        "timestamp": now,
        "role": role,
        "content": content,
        "index": session["message_count"],
    }
    log_path = _session_log_path(session_id)
    with log_path.open("a") as f:
        f.write(json.dumps(entry) + "\n")

    return json.dumps({
        "appended": True,
        "session_id": session_id,
        "index": session["message_count"],
        "role": role,
    })


@tool
def get_session_history(
    session_id: str,
    last_n: int = 50,
) -> str:
    """Retrieve chat history for a session.

    Reads from the persistent JSONL log file. Returns the last N messages.

    Args:
        session_id: Session to retrieve history for.
        last_n: Number of recent messages to return (default 50).
    """
    log_path = _session_log_path(session_id)
    if not log_path.exists():
        return json.dumps({"session_id": session_id, "messages": [], "total": 0})

    messages = []
    with log_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                if entry.get("type") == "message":
                    messages.append(entry)
            except json.JSONDecodeError:
                continue

    # Return last N
    recent = messages[-last_n:]
    return json.dumps({
        "session_id": session_id,
        "messages": recent,
        "total": len(messages),
        "returned": len(recent),
    })


@tool
def list_sessions() -> str:
    """List all chat sessions (both active in-memory and persisted on disk).

    Returns JSON with each session's ID, message count, last activity, and whether
    it's currently active in memory.
    """
    _ensure_dirs()
    sessions = []

    # Collect from disk
    disk_sessions = set()
    for log_file in CHAT_LOGS_DIR.glob("*.jsonl"):
        sid = log_file.stem
        disk_sessions.add(sid)

        # Count messages
        msg_count = 0
        last_ts = None
        with log_file.open() as f:
            for line in f:
                try:
                    entry = json.loads(line.strip())
                    if entry.get("type") == "message":
                        msg_count += 1
                        last_ts = entry.get("timestamp", last_ts)
                except (json.JSONDecodeError, ValueError):
                    continue

        sessions.append({
            "session_id": sid,
            "message_count": msg_count,
            "last_activity": last_ts,
            "active": sid in _active_sessions,
            "log_file": str(log_file),
        })

    # Add in-memory only sessions
    for sid, state in _active_sessions.items():
        if sid not in disk_sessions:
            sessions.append({
                "session_id": sid,
                "message_count": state["message_count"],
                "last_activity": state["last_activity"],
                "active": True,
                "log_file": str(_session_log_path(sid)),
            })

    sessions.sort(key=lambda s: s.get("last_activity") or "", reverse=True)
    return json.dumps({"sessions": sessions, "total": len(sessions)})


@tool
def reset_session(session_id: str) -> str:
    """Reset/clear a chat session (matches telegram-bridge.js /reset command).

    Removes in-memory state and archives the log file.

    Args:
        session_id: Session to reset.
    """
    # Clear in-memory
    _active_sessions.pop(session_id, None)

    # Archive log file (rename with timestamp)
    log_path = _session_log_path(session_id)
    if log_path.exists():
        archive_name = f"{log_path.stem}.{int(time.time())}.jsonl"
        log_path.rename(log_path.parent / archive_name)
        return json.dumps({
            "reset": True,
            "session_id": session_id,
            "archived_as": archive_name,
        })

    return json.dumps({"reset": True, "session_id": session_id, "archived_as": None})


@tool
def summarize_session(session_id: str) -> str:
    """Generate a summary of a chat session using the LLM.

    Reads all messages from the session, sends them to the LLM for summarization,
    and persists the summary to ~/.nemoclaw/summaries/.

    This is the periodic summarization capability.

    Args:
        session_id: Session to summarize.
    """
    _ensure_dirs()

    # Load history
    log_path = _session_log_path(session_id)
    if not log_path.exists():
        return json.dumps({"error": f"Session '{session_id}' not found."})

    messages = []
    with log_path.open() as f:
        for line in f:
            try:
                entry = json.loads(line.strip())
                if entry.get("type") == "message":
                    messages.append(entry)
            except (json.JSONDecodeError, ValueError):
                continue

    if not messages:
        return json.dumps({"error": "No messages to summarize."})

    # Build conversation text for summarization
    conversation_text = "\n".join(
        f"{m['role']}: {m['content'][:500]}" for m in messages
    )

    # Use LLM for summarization
    try:
        from nemoclaw_langchain.models import get_llm
        llm = get_llm()
        summary_prompt = (
            "Summarize the following conversation in 3-5 bullet points. "
            "Focus on key decisions, actions taken, and outcomes.\n\n"
            f"{conversation_text[:8000]}"
        )
        result = llm.invoke(summary_prompt)
        summary_text = result.content if hasattr(result, "content") else str(result)
    except Exception as e:
        summary_text = f"(Summarization failed: {e})"

    # Persist summary
    now = datetime.now(UTC).isoformat()
    summary_data = {
        "session_id": session_id,
        "summarized_at": now,
        "message_count": len(messages),
        "summary": summary_text,
    }
    summary_path = _summary_path(session_id)
    summary_path.write_text(json.dumps(summary_data, indent=2))

    # Also append summary entry to log
    entry = {
        "type": "summary",
        "session_id": session_id,
        "timestamp": now,
        "summary": summary_text,
    }
    with log_path.open("a") as f:
        f.write(json.dumps(entry) + "\n")

    return json.dumps(summary_data)


@tool
def get_session_summary(session_id: str) -> str:
    """Retrieve the most recent summary for a session.

    Args:
        session_id: Session to get summary for.
    """
    summary_path = _summary_path(session_id)
    if summary_path.exists():
        return summary_path.read_text()
    return json.dumps({"session_id": session_id, "summary": None, "error": "No summary found."})


@tool
def chunk_message(text: str, max_length: int = 4000) -> str:
    """Split a message into chunks for delivery (mirrors telegram-bridge.js chunking).

    Telegram limit is 4096 chars; we use 4000 with a 96-char safety margin.

    Args:
        text: Text to chunk.
        max_length: Maximum characters per chunk (default 4000).
    """
    if len(text) <= max_length:
        return json.dumps({"chunks": [text], "count": 1})

    chunks = []
    for i in range(0, len(text), max_length):
        chunks.append(text[i:i + max_length])

    return json.dumps({"chunks": chunks, "count": len(chunks)})
