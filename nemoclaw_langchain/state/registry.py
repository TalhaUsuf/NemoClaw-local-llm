# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multi-sandbox registry management."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel

from nemoclaw_langchain.config import SANDBOXES_REGISTRY_PATH


class SandboxEntry(BaseModel):
    """A registered sandbox instance."""

    name: str
    created_at: str = ""
    model: str | None = None
    provider: str | None = None
    gpu_enabled: bool = False
    policies: list[str] = []
    is_default: bool = False


class SandboxRegistry:
    """Manages the multi-sandbox registry at ~/.nemoclaw/sandboxes.json."""

    def __init__(self, path: Path = SANDBOXES_REGISTRY_PATH) -> None:
        self._path = path

    def _load(self) -> list[SandboxEntry]:
        if not self._path.exists():
            return []
        data = json.loads(self._path.read_text())
        return [SandboxEntry.model_validate(entry) for entry in data]

    def _save(self, entries: list[SandboxEntry]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps([e.model_dump() for e in entries], indent=2)
        )

    def list_sandboxes(self) -> list[SandboxEntry]:
        """List all registered sandboxes."""
        return self._load()

    def get_default(self) -> SandboxEntry | None:
        """Get the default sandbox entry."""
        entries = self._load()
        for entry in entries:
            if entry.is_default:
                return entry
        return entries[0] if entries else None

    def register(self, name: str, **kwargs) -> SandboxEntry:
        """Register a new sandbox."""
        entries = self._load()
        entry = SandboxEntry(
            name=name,
            created_at=datetime.now(UTC).isoformat(),
            is_default=len(entries) == 0,
            **kwargs,
        )
        entries.append(entry)
        self._save(entries)
        return entry

    def unregister(self, name: str) -> bool:
        """Remove a sandbox from the registry."""
        entries = self._load()
        new_entries = [e for e in entries if e.name != name]
        if len(new_entries) == len(entries):
            return False
        if new_entries and not any(e.is_default for e in new_entries):
            new_entries[0].is_default = True
        self._save(new_entries)
        return True
