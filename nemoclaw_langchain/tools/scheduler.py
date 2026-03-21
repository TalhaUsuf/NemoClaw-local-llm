# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Background service management and health-check scheduling tools.

Mirrors the process lifecycle from the original shell scripts:
  - scripts/start-services.sh   → start/stop/status services (nohup + PID files)
  - scripts/nemoclaw-start.sh   → gateway + auto-pair watcher
  - bin/lib/nim.js               → NIM container health polling
  - bin/lib/onboard.js           → sandbox readiness polling
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

from langchain_core.tools import tool

# ---------------------------------------------------------------------------
# Constants (match original scripts/start-services.sh)
# ---------------------------------------------------------------------------

_DEFAULT_SANDBOX = "openclaw"
_DASHBOARD_PORT = 18789


def _pid_dir(sandbox_name: str = _DEFAULT_SANDBOX) -> Path:
    """PID/log directory: /tmp/nemoclaw-services-{sandbox_name}."""
    d = Path(f"/tmp/nemoclaw-services-{sandbox_name}")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _run_cmd(
    args: list[str],
    *,
    check: bool = False,
    timeout: int = 30,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args, capture_output=True, text=True, check=check, timeout=timeout,
    )


# ---------------------------------------------------------------------------
# Low-level PID helpers
# ---------------------------------------------------------------------------


def _read_pid(pidfile: Path) -> int | None:
    """Read a PID from file, return None if missing or stale."""
    if not pidfile.exists():
        return None
    try:
        pid = int(pidfile.read_text().strip())
        os.kill(pid, 0)  # check alive
        return pid
    except (ValueError, ProcessLookupError, PermissionError):
        pidfile.unlink(missing_ok=True)
        return None


def _start_process(
    name: str,
    cmd: list[str],
    sandbox_name: str,
    *,
    env_extra: dict[str, str] | None = None,
) -> dict:
    """Launch a background process with nohup semantics (match start-services.sh)."""
    d = _pid_dir(sandbox_name)
    pidfile = d / f"{name}.pid"
    logfile = d / f"{name}.log"

    # Already running?
    existing = _read_pid(pidfile)
    if existing:
        return {"service": name, "status": "already_running", "pid": existing}

    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)

    with open(logfile, "a") as lf:
        proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=lf,
            env=env,
            start_new_session=True,  # equivalent to nohup
        )

    pidfile.write_text(str(proc.pid))
    return {"service": name, "status": "started", "pid": proc.pid, "log": str(logfile)}


def _stop_process(name: str, sandbox_name: str) -> dict:
    """Stop a managed background process (match start-services.sh stop logic)."""
    d = _pid_dir(sandbox_name)
    pidfile = d / f"{name}.pid"
    pid = _read_pid(pidfile)
    if pid is None:
        return {"service": name, "status": "not_running"}
    try:
        os.kill(pid, signal.SIGTERM)
        # Give it 3s to exit, then force-kill
        for _ in range(6):
            time.sleep(0.5)
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
        else:
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    pidfile.unlink(missing_ok=True)
    return {"service": name, "status": "stopped", "pid": pid}


# ---------------------------------------------------------------------------
# Tools exposed to agents
# ---------------------------------------------------------------------------


@tool
def start_service(
    service_name: str,
    command: str,
    sandbox_name: str = _DEFAULT_SANDBOX,
) -> str:
    """Start a background service (telegram-bridge, cloudflared, gateway, etc.).

    The service runs in the background with stdout/stderr redirected to a log file.
    PID is tracked in /tmp/nemoclaw-services-{sandbox_name}/{service_name}.pid.

    Args:
        service_name: Name of the service (e.g. 'telegram-bridge', 'cloudflared', 'gateway').
        command: Shell-free command string (space-separated args). Example: 'node scripts/telegram-bridge.js'
        sandbox_name: Sandbox this service belongs to.
    """
    # Validate known service names to prevent arbitrary command execution
    allowed_services = {
        "telegram-bridge", "cloudflared", "gateway", "auto-pair-watcher",
        "nim-health-monitor",
    }
    if service_name not in allowed_services:
        return json.dumps({
            "error": f"Unknown service '{service_name}'. Allowed: {sorted(allowed_services)}",
        })

    cmd = command.split()
    result = _start_process(service_name, cmd, sandbox_name)
    return json.dumps(result)


@tool
def stop_service(
    service_name: str,
    sandbox_name: str = _DEFAULT_SANDBOX,
) -> str:
    """Stop a running background service by name.

    Sends SIGTERM, waits 3 seconds, then SIGKILL if needed.

    Args:
        service_name: Name of the service to stop.
        sandbox_name: Sandbox this service belongs to.
    """
    result = _stop_process(service_name, sandbox_name)
    return json.dumps(result)


@tool
def get_service_status(sandbox_name: str = _DEFAULT_SANDBOX) -> str:
    """List all managed background services and their status (running/stopped).

    Returns JSON with each service name, PID, status, and log path.
    """
    d = _pid_dir(sandbox_name)
    services = []
    for pidfile in sorted(d.glob("*.pid")):
        name = pidfile.stem
        pid = _read_pid(pidfile)
        logfile = d / f"{name}.log"
        services.append({
            "service": name,
            "pid": pid,
            "running": pid is not None,
            "log": str(logfile) if logfile.exists() else None,
        })

    # Also check for known services that have logs but no PID
    for logfile in sorted(d.glob("*.log")):
        name = logfile.stem
        if not any(s["service"] == name for s in services):
            services.append({
                "service": name,
                "pid": None,
                "running": False,
                "log": str(logfile),
            })

    return json.dumps({"sandbox": sandbox_name, "services": services})


@tool
def read_service_logs(
    service_name: str,
    sandbox_name: str = _DEFAULT_SANDBOX,
    lines: int = 50,
) -> str:
    """Read the last N lines from a managed service's log file.

    Args:
        service_name: Name of the service.
        sandbox_name: Sandbox the service belongs to.
        lines: Number of tail lines to return (default 50).
    """
    logfile = _pid_dir(sandbox_name) / f"{service_name}.log"
    if not logfile.exists():
        return json.dumps({"error": f"No log file found for service '{service_name}'."})

    try:
        all_lines = logfile.read_text().splitlines()
        tail = all_lines[-lines:] if len(all_lines) > lines else all_lines
        return json.dumps({
            "service": service_name,
            "lines": len(tail),
            "total_lines": len(all_lines),
            "content": "\n".join(tail),
        })
    except Exception as e:
        return json.dumps({"error": str(e)})


# ---------------------------------------------------------------------------
# Health-check polling tools
# ---------------------------------------------------------------------------


@tool
def wait_for_sandbox_ready(
    sandbox_name: str = _DEFAULT_SANDBOX,
    attempts: int = 10,
    delay_seconds: int = 2,
) -> str:
    """Poll until a sandbox is ready (matches bin/lib/onboard.js:waitForSandboxReady).

    Checks `openshell sandbox get <name>` every delay_seconds up to max attempts.

    Args:
        sandbox_name: Sandbox to wait for.
        attempts: Maximum number of polling attempts (default 10).
        delay_seconds: Seconds between attempts (default 2).
    """
    for i in range(attempts):
        try:
            result = _run_cmd(
                ["openshell", "sandbox", "get", sandbox_name, "--json"],
                timeout=5,
            )
            if result.returncode == 0:
                return json.dumps({
                    "ready": True,
                    "sandbox": sandbox_name,
                    "attempts_taken": i + 1,
                })
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass
        if i < attempts - 1:
            time.sleep(delay_seconds)

    return json.dumps({
        "ready": False,
        "sandbox": sandbox_name,
        "attempts_taken": attempts,
        "error": f"Sandbox '{sandbox_name}' not ready after {attempts * delay_seconds}s",
    })


@tool
def wait_for_endpoint_health(
    url: str,
    timeout_seconds: int = 60,
    interval_seconds: int = 5,
) -> str:
    """Poll an HTTP health endpoint until it responds 200 (matches bin/lib/nim.js:waitForNimHealth).

    Useful for NIM containers, vLLM servers, or any OpenAI-compatible endpoint.

    Args:
        url: Health-check URL (e.g. 'http://localhost:8000/v1/models').
        timeout_seconds: Maximum wait time (default 60).
        interval_seconds: Seconds between checks (default 5).
    """
    import httpx

    start = time.monotonic()
    attempts = 0
    last_error = ""

    while (time.monotonic() - start) < timeout_seconds:
        attempts += 1
        try:
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(url)
            if resp.status_code == 200:
                elapsed = time.monotonic() - start
                return json.dumps({
                    "healthy": True,
                    "url": url,
                    "status_code": 200,
                    "attempts": attempts,
                    "elapsed_seconds": round(elapsed, 1),
                })
            last_error = f"HTTP {resp.status_code}"
        except Exception as e:
            last_error = str(e)

        remaining = timeout_seconds - (time.monotonic() - start)
        if remaining > interval_seconds:
            time.sleep(interval_seconds)
        else:
            break

    elapsed = time.monotonic() - start
    return json.dumps({
        "healthy": False,
        "url": url,
        "attempts": attempts,
        "elapsed_seconds": round(elapsed, 1),
        "last_error": last_error,
    })


@tool
def schedule_health_check(
    service_name: str,
    health_url: str,
    interval_seconds: int = 30,
    sandbox_name: str = _DEFAULT_SANDBOX,
) -> str:
    """Start a recurring background health-check for a service endpoint.

    Launches a lightweight Python process that polls the URL at the given interval
    and writes results to the service log. Stop with stop_service().

    Args:
        service_name: Logical name for this health monitor (used as PID/log key).
        health_url: URL to GET for health checks.
        interval_seconds: Seconds between checks (default 30).
        sandbox_name: Sandbox this monitor belongs to.
    """
    # Build inline Python script for the monitor
    monitor_script = f"""
import httpx, time, datetime
while True:
    ts = datetime.datetime.now().isoformat()
    try:
        r = httpx.get("{health_url}", timeout=5.0)
        print(f"[{{ts}}] {{r.status_code}} OK" if r.status_code == 200 else f"[{{ts}}] {{r.status_code}} WARN", flush=True)
    except Exception as e:
        print(f"[{{ts}}] ERROR {{e}}", flush=True)
    time.sleep({interval_seconds})
"""
    d = _pid_dir(sandbox_name)
    pidfile = d / f"{service_name}.pid"
    logfile = d / f"{service_name}.log"

    existing = _read_pid(pidfile)
    if existing:
        return json.dumps({
            "service": service_name,
            "status": "already_running",
            "pid": existing,
        })

    import sys

    with open(logfile, "a") as lf:
        proc = subprocess.Popen(
            [sys.executable, "-c", monitor_script],
            stdout=lf,
            stderr=lf,
            start_new_session=True,
        )

    pidfile.write_text(str(proc.pid))
    return json.dumps({
        "service": service_name,
        "status": "started",
        "pid": proc.pid,
        "health_url": health_url,
        "interval_seconds": interval_seconds,
        "log": str(logfile),
    })
