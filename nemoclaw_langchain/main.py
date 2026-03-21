# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NemoClaw CLI entry point. Replaces the TypeScript commander.js CLI."""

from __future__ import annotations

import logging
import subprocess
import sys
from typing import Optional

import typer
from rich.console import Console

app = typer.Typer(
    name="nemoclaw",
    help="NemoClaw — OpenClaw sandbox management powered by LangChain agents.",
    no_args_is_help=True,
)
console = Console()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(name)s %(message)s",
)


def _get_orchestrator():
    """Lazy-load the orchestrator agent."""
    from nemoclaw_langchain.agents.orchestrator import create_orchestrator_agent

    return create_orchestrator_agent()


def _invoke(message: str, confirmed: bool = False) -> str:
    """Invoke the orchestrator agent and return the final response."""
    agent = _get_orchestrator()
    state = {"messages": [("user", message)]}
    if confirmed:
        state["confirmed"] = True
    result = agent.invoke(state)
    return result["messages"][-1].content


# ---------------------------------------------------------------------------
# CLI commands
# ---------------------------------------------------------------------------


@app.command()
def launch(
    force: bool = typer.Option(False, "--force", help="Force launch even with existing installation"),
    profile: str = typer.Option("default", "--profile", help="Blueprint profile to use"),
):
    """Fresh setup: bootstrap OpenClaw inside an OpenShell sandbox."""
    console.print("[bold]NemoClaw launch[/bold]: setting up OpenClaw inside OpenShell\n")
    result = _invoke(
        f"Launch a new OpenClaw sandbox with profile='{profile}', force={force}. "
        f"Steps: resolve blueprint, verify integrity, create sandbox, configure inference, save state."
    )
    console.print(result)


@app.command()
def migrate(
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be done without executing"),
    profile: str = typer.Option("default", "--profile", help="Blueprint profile to use"),
    skip_backup: bool = typer.Option(False, "--skip-backup", help="Skip creating a backup snapshot"),
    confirm: bool = typer.Option(False, "--confirm", help="Confirm the migration"),
):
    """Migrate host OpenClaw installation into an OpenShell sandbox."""
    console.print("[bold]NemoClaw migrate[/bold]: migrating host OpenClaw to sandbox\n")
    result = _invoke(
        f"Migrate host OpenClaw installation into a sandbox with "
        f"profile='{profile}', dry_run={dry_run}, skip_backup={skip_backup}. "
        f"Steps: detect host install, create snapshot, create sandbox, sync state, verify.",
        confirmed=confirm,
    )
    console.print(result)


@app.command()
def connect(
    sandbox: str = typer.Option("openclaw", "--sandbox", help="Sandbox name to connect to"),
):
    """Open an interactive shell inside the OpenClaw sandbox."""
    console.print(f"Connecting to sandbox: {sandbox}")
    console.print("Type 'exit' to return to your host shell.\n")

    try:
        exit_code = subprocess.call(["openshell", "sandbox", "connect", sandbox])
        if exit_code != 0:
            console.print(f"\nSandbox '{sandbox}' exited with code {exit_code}.")
            console.print("Run 'nemoclaw status' to check available sandboxes.")
    except FileNotFoundError:
        console.print("[red]Error:[/red] openshell CLI not found. Is OpenShell installed?")


@app.command()
def status(
    json_output: bool = typer.Option(False, "--json", help="Output status as JSON"),
):
    """Show sandbox, blueprint, and inference state."""
    fmt = " as JSON" if json_output else ""
    result = _invoke(f"Show full NemoClaw status{fmt}. Check sandbox state, inference config, and blueprint version.")
    console.print(result)


@app.command()
def logs(
    follow: bool = typer.Option(False, "-f", "--follow", help="Follow log output"),
    lines: int = typer.Option(50, "-n", "--lines", help="Number of log lines to show"),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Specific run ID to show logs for"),
):
    """Stream blueprint execution and sandbox logs."""
    result = _invoke(
        f"Stream logs from the sandbox: follow={follow}, lines={lines}, run_id={run_id}"
    )
    console.print(result)


@app.command()
def eject(
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Specific run ID to rollback"),
    confirm: bool = typer.Option(False, "--confirm", help="Confirm the eject operation"),
):
    """Rollback from OpenShell and restore host installation."""
    if not confirm:
        console.print("[bold]Eject will:[/bold]")
        console.print("  1. Stop the OpenShell sandbox")
        console.print("  2. Rollback blueprint state")
        console.print("  3. Restore ~/.openclaw from snapshot")
        console.print("  4. Clear NemoClaw state")
        console.print("\nRun with --confirm to proceed.")
        return

    result = _invoke(
        f"Eject from sandbox and restore host OpenClaw. run_id={run_id}. "
        f"Steps: load state, verify snapshot, rollback blueprint, restore host, clear state.",
        confirmed=True,
    )
    console.print(result)


@app.command()
def onboard(
    api_key: Optional[str] = typer.Option(None, "--api-key", help="API key for the inference provider"),
    endpoint: Optional[str] = typer.Option(None, "--endpoint", help="Endpoint type (build, ncp, nim-local, vllm, ollama, custom)"),
    endpoint_url: Optional[str] = typer.Option(None, "--endpoint-url", help="Custom endpoint URL"),
    ncp_partner: Optional[str] = typer.Option(None, "--ncp-partner", help="NCP partner name"),
    model: Optional[str] = typer.Option(None, "--model", help="Model to use"),
):
    """Interactive setup: configure inference endpoint, credential, and model."""
    parts = []
    if api_key:
        parts.append(f"api_key=<provided>")
    if endpoint:
        parts.append(f"endpoint_type={endpoint}")
    if endpoint_url:
        parts.append(f"endpoint_url={endpoint_url}")
    if ncp_partner:
        parts.append(f"ncp_partner={ncp_partner}")
    if model:
        parts.append(f"model={model}")

    params = ", ".join(parts) if parts else "interactive mode"
    result = _invoke(f"Onboard inference configuration: {params}")
    console.print(result)


@app.command()
def chat():
    """Interactive chat mode for conversational AI."""
    console.print("[bold]NemoClaw Chat[/bold] (powered by qwen3-235b)")
    console.print("Type 'exit' or 'quit' to leave.\n")

    agent = _get_orchestrator()
    messages = []

    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nGoodbye!")
            break

        if user_input.lower() in ("exit", "quit", ""):
            if user_input.lower() in ("exit", "quit"):
                console.print("Goodbye!")
                break
            continue

        messages.append(("user", user_input))
        result = agent.invoke({"messages": messages})
        response = result["messages"][-1].content
        messages = result["messages"]
        console.print(f"\n{response}\n")


@app.command(name="gateway-start")
def gateway_start_cmd():
    """Start the OpenShell gateway."""
    result = _invoke("Start the OpenShell gateway. Destroy any existing gateway first, then start fresh.")
    console.print(result)


@app.command(name="gateway-stop")
def gateway_stop_cmd():
    """Stop the OpenShell gateway."""
    result = _invoke("Stop and destroy the OpenShell gateway.", confirmed=True)
    console.print(result)


@app.command(name="gateway-status")
def gateway_status_cmd():
    """Check gateway connection status."""
    result = _invoke("Check the OpenShell gateway connection status.")
    console.print(result)


@app.command(name="session-list")
def session_list_cmd():
    """List all chat sessions."""
    result = _invoke("List all chat sessions with message counts and last activity.")
    console.print(result)


@app.command(name="session-summarize")
def session_summarize_cmd(
    session_id: str = typer.Argument(help="Session ID to summarize"),
):
    """Summarize a chat session using the LLM."""
    result = _invoke(f"Summarize chat session '{session_id}' into 3-5 bullet points.")
    console.print(result)


@app.command(name="service-start")
def service_start(
    service: str = typer.Argument(help="Service name (telegram-bridge, cloudflared, gateway, auto-pair-watcher, nim-health-monitor)"),
    command: str = typer.Option("", "--command", help="Command to run (e.g. 'node scripts/telegram-bridge.js')"),
    sandbox: str = typer.Option("openclaw", "--sandbox", help="Sandbox this service belongs to"),
):
    """Start a background service."""
    parts = [f"Start background service '{service}'"]
    if command:
        parts.append(f"with command: {command}")
    parts.append(f"for sandbox '{sandbox}'")
    result = _invoke(". ".join(parts))
    console.print(result)


@app.command(name="service-stop")
def service_stop(
    service: str = typer.Argument(help="Service name to stop"),
    sandbox: str = typer.Option("openclaw", "--sandbox", help="Sandbox this service belongs to"),
):
    """Stop a running background service."""
    result = _invoke(f"Stop background service '{service}' for sandbox '{sandbox}'.")
    console.print(result)


@app.command(name="service-status")
def service_status(
    sandbox: str = typer.Option("openclaw", "--sandbox", help="Sandbox to list services for"),
):
    """List all managed background services and their status."""
    result = _invoke(f"List all running background services for sandbox '{sandbox}'.")
    console.print(result)


@app.command(name="service-logs")
def service_logs(
    service: str = typer.Argument(help="Service name to read logs for"),
    lines: int = typer.Option(50, "-n", "--lines", help="Number of log lines to show"),
    sandbox: str = typer.Option("openclaw", "--sandbox", help="Sandbox this service belongs to"),
):
    """Read logs from a background service."""
    result = _invoke(f"Read the last {lines} log lines from service '{service}' for sandbox '{sandbox}'.")
    console.print(result)


@app.command(name="health-check")
def health_check(
    url: str = typer.Argument(help="HTTP endpoint URL to check"),
    timeout: int = typer.Option(60, "--timeout", help="Maximum wait time in seconds"),
    interval: int = typer.Option(5, "--interval", help="Seconds between checks"),
):
    """Wait for an HTTP endpoint to become healthy."""
    result = _invoke(
        f"Wait for endpoint {url} to become healthy. "
        f"Timeout: {timeout}s, check interval: {interval}s."
    )
    console.print(result)


@app.command(name="health-monitor")
def health_monitor(
    name: str = typer.Argument(help="Name for this health monitor"),
    url: str = typer.Argument(help="HTTP endpoint URL to monitor"),
    interval: int = typer.Option(30, "--interval", help="Seconds between health checks"),
    sandbox: str = typer.Option("openclaw", "--sandbox", help="Sandbox this monitor belongs to"),
):
    """Start a recurring background health-check monitor."""
    result = _invoke(
        f"Schedule a recurring health check named '{name}' for endpoint {url}, "
        f"checking every {interval} seconds for sandbox '{sandbox}'."
    )
    console.print(result)


@app.command()
def preflight():
    """Run system preflight checks (Docker, OpenShell, ports, GPU)."""
    result = _invoke(
        "Run all preflight checks: Docker running, OpenShell installed, ports 8080 and 18789 available, "
        "detect GPU hardware. Report any issues."
    )
    console.print(result)


@app.command(name="nim-start")
def nim_start(
    model: str = typer.Option("nvidia/nemotron-3-nano-30b-a3b", "--model", help="NIM model to run"),
    sandbox: str = typer.Option("openclaw", "--sandbox", help="Sandbox this NIM serves"),
    port: int = typer.Option(8000, "--port", help="Host port for NIM"),
):
    """Start a local NIM inference container."""
    result = _invoke(
        f"Start NIM container for model '{model}' serving sandbox '{sandbox}' on port {port}. "
        f"Pull the image, start container, wait for health."
    )
    console.print(result)


@app.command(name="nim-stop")
def nim_stop(
    sandbox: str = typer.Option("openclaw", "--sandbox", help="Sandbox whose NIM to stop"),
):
    """Stop the NIM inference container."""
    result = _invoke(f"Stop and remove the NIM container for sandbox '{sandbox}'.")
    console.print(result)


@app.command(name="nim-status")
def nim_status_cmd(
    sandbox: str = typer.Option("openclaw", "--sandbox", help="Sandbox whose NIM to check"),
):
    """Check NIM container status and health."""
    result = _invoke(f"Check NIM container status and health for sandbox '{sandbox}'.")
    console.print(result)


@app.command(name="sandbox-list")
def sandbox_list():
    """List all registered sandboxes."""
    result = _invoke("List all sandboxes in the registry with their model, provider, GPU status, and policies.")
    console.print(result)


@app.command(name="credentials")
def credentials_cmd():
    """List all stored credentials (masked)."""
    result = _invoke("List all stored credentials with masked values.")
    console.print(result)


@app.command(name="policy-add")
def policy_add(
    preset: str = typer.Argument(help="Policy preset name (e.g., slack, docker, telegram)"),
    sandbox: str = typer.Option("openclaw", "--sandbox", help="Sandbox to apply policy to"),
):
    """Add a policy preset to a sandbox."""
    result = _invoke(f"Apply policy preset '{preset}' to sandbox '{sandbox}'.")
    console.print(result)


@app.command(name="policy-list")
def policy_list(
    sandbox: str = typer.Option("openclaw", "--sandbox", help="Sandbox to list policies for"),
):
    """List active policies for a sandbox."""
    result = _invoke(f"List all active policies for sandbox '{sandbox}'.")
    console.print(result)


if __name__ == "__main__":
    app()
