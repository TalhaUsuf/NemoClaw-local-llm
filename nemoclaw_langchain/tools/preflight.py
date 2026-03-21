# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""System preflight and detection tools. Ports bin/lib/preflight.js + parts of onboard.js.

Handles:
  - Port availability checks
  - Docker runtime detection
  - Ollama detection and health
  - OpenShell/OpenClaw version detection
  - OS/architecture detection
"""

from __future__ import annotations

import json
import os
import platform
import subprocess

from langchain_core.tools import tool


def _run_cmd(args: list[str], *, timeout: int = 10) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=False, timeout=timeout)


@tool
def check_port_available(port: int) -> str:
    """Check if a TCP port is available (not in use).

    Uses lsof on Linux/macOS. Returns JSON with availability and blocking process info.

    Args:
        port: TCP port number to check.
    """
    try:
        result = _run_cmd(["lsof", "-i", f":{port}", "-sTCP:LISTEN", "-P", "-n"])
        if result.returncode == 0 and result.stdout.strip():
            # Port is in use
            lines = result.stdout.strip().split("\n")
            return json.dumps({
                "available": False,
                "port": port,
                "blocking_process": lines[1] if len(lines) > 1 else lines[0],
            })
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    return json.dumps({"available": True, "port": port})


@tool
def detect_docker() -> str:
    """Check if Docker is installed and running.

    Also detects Colima socket on macOS.
    """
    # Check docker command exists
    try:
        version_result = _run_cmd(["docker", "--version"])
        if version_result.returncode != 0:
            return json.dumps({"installed": False, "running": False, "version": None})
    except FileNotFoundError:
        return json.dumps({"installed": False, "running": False, "version": None})

    version = version_result.stdout.strip()

    # Check docker is running
    try:
        info_result = _run_cmd(["docker", "info"], timeout=10)
        running = info_result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        running = False

    # Detect Colima socket
    home = os.path.expanduser("~")
    colima_sockets = [
        os.path.join(home, ".colima", "default", "docker.sock"),
        os.path.join(home, ".config", "colima", "default", "docker.sock"),
    ]
    colima_socket = next((s for s in colima_sockets if os.path.exists(s)), None)

    return json.dumps({
        "installed": True,
        "running": running,
        "version": version,
        "colima_socket": colima_socket,
    })


@tool
def detect_ollama() -> str:
    """Check if Ollama is installed and running.

    Checks:
      1. `command -v ollama` for installation
      2. `curl http://localhost:11434/api/tags` for running status
    """
    # Check installed
    try:
        result = _run_cmd(["which", "ollama"])
        installed = result.returncode == 0
    except FileNotFoundError:
        installed = False

    # Check running
    running = False
    if installed:
        try:
            import httpx
            with httpx.Client(timeout=3.0) as client:
                resp = client.get("http://localhost:11434/api/tags")
                running = resp.status_code == 200
        except Exception:
            pass

    return json.dumps({
        "installed": installed,
        "running": running,
        "endpoint": "http://localhost:11434" if running else None,
    })


@tool
def detect_openshell_version() -> str:
    """Get the installed OpenShell CLI version."""
    try:
        result = _run_cmd(["openshell", "--version"])
        if result.returncode == 0:
            return json.dumps({"installed": True, "version": result.stdout.strip()})
    except FileNotFoundError:
        pass
    return json.dumps({"installed": False, "version": None})


@tool
def detect_openclaw_version() -> str:
    """Get the installed OpenClaw version."""
    try:
        result = _run_cmd(["openclaw", "--version"])
        if result.returncode == 0:
            return json.dumps({"installed": True, "version": result.stdout.strip()})
    except FileNotFoundError:
        pass
    return json.dumps({"installed": False, "version": None})


@tool
def get_system_info() -> str:
    """Get OS, architecture, and platform information for preflight checks."""
    return json.dumps({
        "os": platform.system(),
        "arch": platform.machine(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "home": os.path.expanduser("~"),
    })


@tool
def run_preflight_checks() -> str:
    """Run all preflight checks in one call.

    Checks: ports (8080, 18789), Docker, OpenShell, system info.
    Returns a comprehensive preflight report.
    """
    checks: dict = {}

    # System
    checks["system"] = {
        "os": platform.system(),
        "arch": platform.machine(),
    }

    # Docker
    try:
        docker_v = _run_cmd(["docker", "--version"])
        docker_info = _run_cmd(["docker", "info"], timeout=10)
        checks["docker"] = {
            "installed": docker_v.returncode == 0,
            "running": docker_info.returncode == 0,
        }
    except (FileNotFoundError, subprocess.TimeoutExpired):
        checks["docker"] = {"installed": False, "running": False}

    # OpenShell
    try:
        os_v = _run_cmd(["openshell", "--version"])
        checks["openshell"] = {
            "installed": os_v.returncode == 0,
            "version": os_v.stdout.strip() if os_v.returncode == 0 else None,
        }
    except FileNotFoundError:
        checks["openshell"] = {"installed": False, "version": None}

    # Ports
    for port in [8080, 18789]:
        try:
            result = _run_cmd(["lsof", "-i", f":{port}", "-sTCP:LISTEN", "-P", "-n"])
            checks[f"port_{port}"] = {"available": result.returncode != 0 or not result.stdout.strip()}
        except (FileNotFoundError, subprocess.TimeoutExpired):
            checks[f"port_{port}"] = {"available": True}  # assume available if can't check

    # Overall
    all_ok = (
        checks["docker"].get("running", False)
        and checks["openshell"].get("installed", False)
        and checks.get("port_8080", {}).get("available", True)
        and checks.get("port_18789", {}).get("available", True)
    )
    checks["ready"] = all_ok

    return json.dumps(checks)
