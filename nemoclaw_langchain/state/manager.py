# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""JSON state persistence for NemoClaw. Mirrors blueprint/state.ts."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from nemoclaw_langchain.config import (
    CONFIG_PATH,
    NEMOCLAW_DIR,
    STATE_DIR,
    NemoClawOnboardConfig,
    NemoClawState,
)


class StateManager:
    """Manages NemoClaw persistent state and onboard config."""

    def __init__(
        self,
        state_dir: Path = STATE_DIR,
        config_path: Path = CONFIG_PATH,
    ) -> None:
        self._state_dir = state_dir
        self._config_path = config_path

    # -- Plugin state ----------------------------------------------------------

    def load_state(self) -> NemoClawState:
        """Load plugin state from disk, returning blank state if absent."""
        self._state_dir.mkdir(parents=True, exist_ok=True)
        path = self._state_dir / "nemoclaw.json"
        if not path.exists():
            return NemoClawState(updated_at=datetime.now(UTC).isoformat())
        return NemoClawState.model_validate_json(path.read_text())

    def save_state(self, state: NemoClawState) -> None:
        """Persist plugin state to disk."""
        self._state_dir.mkdir(parents=True, exist_ok=True)
        state.updated_at = datetime.now(UTC).isoformat()
        if not state.created_at:
            state.created_at = state.updated_at
        (self._state_dir / "nemoclaw.json").write_text(
            state.model_dump_json(indent=2)
        )

    def clear_state(self) -> None:
        """Reset plugin state to blank."""
        self._state_dir.mkdir(parents=True, exist_ok=True)
        path = self._state_dir / "nemoclaw.json"
        blank = NemoClawState(updated_at=datetime.now(UTC).isoformat())
        path.write_text(blank.model_dump_json(indent=2))

    # -- Onboard config --------------------------------------------------------

    def load_onboard_config(self) -> NemoClawOnboardConfig | None:
        """Load onboard config from disk, returning None if absent."""
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._config_path.exists():
            return None
        return NemoClawOnboardConfig.model_validate_json(self._config_path.read_text())

    def save_onboard_config(self, config: NemoClawOnboardConfig) -> None:
        """Persist onboard config to disk."""
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        self._config_path.write_text(config.model_dump_json(indent=2))

    def clear_onboard_config(self) -> None:
        """Remove onboard config file."""
        if self._config_path.exists():
            self._config_path.unlink()

    # -- Run state -------------------------------------------------------------

    def save_run_state(self, run_id: str, data: dict) -> None:
        """Save per-run plan data."""
        run_dir = self._state_dir / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        import json

        (run_dir / "plan.json").write_text(json.dumps(data, indent=2))

    def load_run_state(self, run_id: str) -> dict | None:
        """Load a specific run's plan data."""
        import json

        plan_file = self._state_dir / "runs" / run_id / "plan.json"
        if not plan_file.exists():
            return None
        return json.loads(plan_file.read_text())

    def list_runs(self) -> list[str]:
        """List all run IDs, most recent first."""
        runs_dir = self._state_dir / "runs"
        if not runs_dir.exists():
            return []
        return sorted(
            [d.name for d in runs_dir.iterdir() if d.is_dir()],
            reverse=True,
        )


# Module-level singleton for convenience
_default_manager: StateManager | None = None


def get_state_manager() -> StateManager:
    """Get the default StateManager singleton."""
    global _default_manager
    if _default_manager is None:
        _default_manager = StateManager()
    return _default_manager
