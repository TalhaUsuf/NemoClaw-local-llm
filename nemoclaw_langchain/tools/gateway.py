# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Gateway management, port forwarding, and sandbox file operations.

Fills gaps for:
  - openshell gateway start/destroy (from bin/lib/onboard.js)
  - openshell forward start/stop (port forwarding)
  - openshell sandbox cp (file copy host↔sandbox)
  - Auto-device-pairing watcher (from scripts/nemoclaw-start.sh)
"""

from __future__ import annotations

import json
import subprocess

from langchain_core.tools import tool


def _run_cmd(args: list[str], *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=False, timeout=timeout)


# ---------------------------------------------------------------------------
# Gateway Management
# ---------------------------------------------------------------------------


@tool
def start_gateway(name: str = "nemoclaw") -> str:
    """Start the OpenShell gateway (k3s in Docker).

    Matches bin/lib/onboard.js gateway lifecycle:
      1. Destroy any existing gateway
      2. Start fresh gateway
      3. Wait for "Connected" status

    Args:
        name: Gateway name (default: 'nemoclaw').
    """
    # Cleanup first
    _run_cmd(["openshell", "gateway", "destroy", "-g", name], timeout=15)

    # Start
    result = _run_cmd(["openshell", "gateway", "start", "--name", name], timeout=60)
    if result.returncode != 0:
        return json.dumps({
            "started": False,
            "error": f"Gateway start failed: {result.stderr[:200]}",
        })

    # Health check (5 retries × 2s, matches onboard.js)
    import time
    for attempt in range(5):
        check = _run_cmd(["openshell", "status"])
        if "Connected" in check.stdout:
            return json.dumps({"started": True, "name": name, "status": "Connected"})
        time.sleep(2)

    return json.dumps({
        "started": True,
        "name": name,
        "status": "starting",
        "warning": "Gateway started but not yet connected after 10s. It may still be initializing.",
    })


@tool
def stop_gateway(name: str = "nemoclaw") -> str:
    """Stop and destroy the OpenShell gateway.

    Args:
        name: Gateway name to destroy.
    """
    result = _run_cmd(["openshell", "gateway", "destroy", "-g", name], timeout=30)
    if result.returncode != 0:
        return json.dumps({"stopped": False, "error": result.stderr[:200]})
    return json.dumps({"stopped": True, "name": name})


@tool
def get_gateway_status() -> str:
    """Check the OpenShell gateway connection status."""
    result = _run_cmd(["openshell", "status"])
    connected = "Connected" in result.stdout if result.returncode == 0 else False
    return json.dumps({
        "connected": connected,
        "output": result.stdout.strip()[:500] if result.stdout else "",
    })


# ---------------------------------------------------------------------------
# Port Forwarding
# ---------------------------------------------------------------------------


@tool
def start_port_forward(
    sandbox_name: str = "openclaw",
    local_port: int = 18789,
    remote_port: int = 18789,
) -> str:
    """Start port forwarding from host to sandbox.

    Runs: openshell forward start --sandbox SANDBOX --local-port PORT --remote-port PORT

    Args:
        sandbox_name: Target sandbox.
        local_port: Port on the host.
        remote_port: Port inside the sandbox.
    """
    result = _run_cmd([
        "openshell", "forward", "start",
        "--sandbox", sandbox_name,
        "--local-port", str(local_port),
        "--remote-port", str(remote_port),
    ], timeout=15)

    if result.returncode != 0:
        return json.dumps({
            "forwarding": False,
            "error": result.stderr[:200] if result.stderr else "Forward start failed",
        })
    return json.dumps({
        "forwarding": True,
        "sandbox": sandbox_name,
        "local_port": local_port,
        "remote_port": remote_port,
    })


@tool
def stop_port_forward(
    sandbox_name: str = "openclaw",
    local_port: int = 18789,
) -> str:
    """Stop port forwarding.

    Args:
        sandbox_name: Target sandbox.
        local_port: Host port to stop forwarding.
    """
    result = _run_cmd([
        "openshell", "forward", "stop",
        "--sandbox", sandbox_name,
        "--local-port", str(local_port),
    ], timeout=10)

    if result.returncode != 0:
        return json.dumps({"stopped": False, "error": result.stderr[:200]})
    return json.dumps({"stopped": True, "sandbox": sandbox_name, "local_port": local_port})


# ---------------------------------------------------------------------------
# Sandbox File Copy
# ---------------------------------------------------------------------------


@tool
def sandbox_copy(
    source: str,
    destination: str,
    sandbox_name: str = "openclaw",
) -> str:
    """Copy files between host and sandbox using openshell sandbox cp.

    Supports both directions:
      - Host → Sandbox:  sandbox_copy('/path/on/host', 'openclaw:/sandbox/path')
      - Sandbox → Host:  sandbox_copy('openclaw:/sandbox/path', '/path/on/host')

    Use 'SANDBOX_NAME:/path' format for sandbox paths.

    Args:
        source: Source path (local or sandbox:path).
        destination: Destination path (local or sandbox:path).
        sandbox_name: Sandbox name (used if not embedded in paths).
    """
    result = _run_cmd([
        "openshell", "sandbox", "cp", source, destination,
    ], timeout=60)

    if result.returncode != 0:
        return json.dumps({
            "copied": False,
            "error": result.stderr[:200] if result.stderr else "Copy failed",
        })
    return json.dumps({
        "copied": True,
        "source": source,
        "destination": destination,
    })


@tool
def sandbox_exec(
    sandbox_name: str,
    command: str,
) -> str:
    """Execute a command inside a sandbox via openshell sandbox connect.

    Equivalent to: openshell sandbox connect SANDBOX -- COMMAND

    Args:
        sandbox_name: Sandbox to execute in.
        command: Shell command to run inside the sandbox.
    """
    result = _run_cmd(
        ["openshell", "sandbox", "connect", sandbox_name, "--", "sh", "-c", command],
        timeout=60,
    )
    return json.dumps({
        "exit_code": result.returncode,
        "stdout": result.stdout[-2000:] if len(result.stdout) > 2000 else result.stdout,
        "stderr": result.stderr[:500] if result.stderr else "",
    })
