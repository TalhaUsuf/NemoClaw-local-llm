# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sandbox lifecycle tools for LangChain agents. Wraps openshell CLI commands."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from langchain_core.tools import tool

from nemoclaw_langchain.config import DEFAULT_FORWARD_PORTS, DEFAULT_SANDBOX_IMAGE


def _run_cmd(
    args: list[str],
    *,
    check: bool = False,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    """Run a command safely (never shell=True)."""
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        check=check,
        timeout=timeout,
    )


def _is_inside_sandbox() -> bool:
    """Detect if running inside an OpenShell sandbox."""
    return Path("/sandbox/.openclaw").exists() or Path("/sandbox/.nemoclaw").exists()


@tool
def create_sandbox(
    name: str = "openclaw",
    image: str = DEFAULT_SANDBOX_IMAGE,
    forward_ports: list[int] | None = None,
) -> str:
    """Create an OpenShell sandbox for running OpenClaw. Returns status message."""
    if forward_ports is None:
        forward_ports = DEFAULT_FORWARD_PORTS

    args = ["openshell", "sandbox", "create", "--from", image, "--name", name]
    for port in forward_ports:
        args.extend(["--forward", str(port)])

    result = _run_cmd(args)
    if result.returncode != 0:
        if "already exists" in (result.stderr or ""):
            return f"Sandbox '{name}' already exists, reusing."
        return f"Error creating sandbox: {result.stderr}"
    return f"Sandbox '{name}' created successfully from image {image}."


@tool
def destroy_sandbox(name: str = "openclaw") -> str:
    """Stop and remove an OpenShell sandbox. This is destructive and requires confirmation."""
    # Stop
    stop_result = _run_cmd(["openshell", "sandbox", "stop", name])
    if stop_result.returncode != 0 and "not running" not in (stop_result.stderr or ""):
        return f"Warning: Could not stop sandbox '{name}': {stop_result.stderr}"

    # Remove
    remove_result = _run_cmd(["openshell", "sandbox", "remove", name])
    if remove_result.returncode != 0:
        return f"Error removing sandbox '{name}': {remove_result.stderr}"

    return f"Sandbox '{name}' stopped and removed."


@tool
def get_sandbox_status(name: str = "openclaw") -> str:
    """Get the current status of an OpenShell sandbox including running state and uptime."""
    if _is_inside_sandbox():
        return json.dumps({
            "name": name,
            "running": False,
            "uptime": None,
            "inside_sandbox": True,
            "note": "Cannot query host sandbox state from inside the sandbox.",
        })

    try:
        result = _run_cmd(
            ["openshell", "sandbox", "status", name, "--json"],
            timeout=5,
        )
        if result.returncode != 0:
            return json.dumps({
                "name": name,
                "running": False,
                "uptime": None,
                "inside_sandbox": False,
            })

        parsed = json.loads(result.stdout)
        return json.dumps({
            "name": name,
            "running": parsed.get("state") == "running",
            "uptime": parsed.get("uptime"),
            "inside_sandbox": False,
        })
    except (subprocess.TimeoutExpired, json.JSONDecodeError, FileNotFoundError):
        return json.dumps({
            "name": name,
            "running": False,
            "uptime": None,
            "inside_sandbox": False,
        })


@tool
def connect_sandbox(name: str = "openclaw") -> str:
    """Open an interactive shell into an OpenShell sandbox. Returns connection status."""
    try:
        exit_code = subprocess.call(
            ["openshell", "sandbox", "connect", name],
        )
        if exit_code == 0:
            return f"Disconnected from sandbox '{name}'."
        return f"Sandbox '{name}' exited with code {exit_code}."
    except FileNotFoundError:
        return "Error: openshell CLI not found. Is OpenShell installed?"


@tool
def stream_logs(
    name: str = "openclaw",
    follow: bool = False,
    lines: int = 50,
) -> str:
    """Stream or tail logs from an OpenShell sandbox. Returns log content."""
    if _is_inside_sandbox():
        return "Cannot stream logs from inside the sandbox."

    # Check if sandbox is running first
    try:
        status_result = _run_cmd(
            ["openshell", "sandbox", "get", name, "--json"],
            timeout=5,
        )
        if status_result.returncode != 0:
            return f"Sandbox '{name}' is not running. No live logs available."

        parsed = json.loads(status_result.stdout)
        if parsed.get("state") != "running":
            return f"Sandbox '{name}' is not running. No live logs available."
    except (subprocess.TimeoutExpired, json.JSONDecodeError, FileNotFoundError):
        return f"Sandbox '{name}' is not running. No live logs available."

    # Stream logs
    args = ["openshell", "sandbox", "connect", name, "--", "tail"]
    if follow:
        args.append("-f")
    args.extend(["-n", str(lines)])
    args.extend(["/tmp/nemoclaw.log", "/tmp/openclaw.log"])

    try:
        result = _run_cmd(args, timeout=10 if not follow else 60)
        return result.stdout or "No log output."
    except subprocess.TimeoutExpired:
        return "Log streaming timed out."
