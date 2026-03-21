# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Infrastructure agent for sandbox lifecycle management."""

from __future__ import annotations

from langchain.agents import create_agent

from nemoclaw_langchain.middleware.logging_mw import LoggingMiddleware, log_tool_execution
from nemoclaw_langchain.middleware.safety import SafetyMiddleware
from nemoclaw_langchain.models import get_llm
from nemoclaw_langchain.tools.blueprint import (
    blueprint_apply,
    blueprint_plan,
    blueprint_rollback,
    blueprint_status,
)
from nemoclaw_langchain.tools.nim import (
    detect_gpu,
    get_nim_status,
    list_nim_models,
    start_nim_container,
    stop_nim_container,
)
from nemoclaw_langchain.tools.preflight import (
    check_port_available,
    detect_docker,
    detect_ollama,
    detect_openclaw_version,
    detect_openshell_version,
    get_system_info,
    run_preflight_checks,
)
from nemoclaw_langchain.tools.registry import (
    get_registered_sandbox,
    list_registered_sandboxes,
    register_sandbox,
    remove_sandbox_from_registry,
    update_sandbox_registry,
)
from nemoclaw_langchain.tools.gateway import (
    get_gateway_status,
    sandbox_copy,
    sandbox_exec,
    start_gateway,
    start_port_forward,
    stop_gateway,
    stop_port_forward,
)
from nemoclaw_langchain.tools.openclaw_config import (
    generate_openclaw_config,
    get_dashboard_url,
    get_openclaw_config,
    setup_sandbox_entrypoint,
)
from nemoclaw_langchain.tools.sandbox import (
    connect_sandbox,
    create_sandbox,
    destroy_sandbox,
    get_sandbox_status,
    stream_logs,
)

INFRASTRUCTURE_SYSTEM_PROMPT = """\
You are the Infrastructure Agent for NemoClaw.
You manage OpenShell sandbox lifecycle: creation, destruction, status checks,
connecting to sandboxes, and streaming logs.

Your responsibilities:
- Launch new sandboxes using the correct image and port configuration
- Check sandbox health and status
- Stream logs from running sandboxes
- Destroy sandboxes when explicitly requested (requires confirmation)
- Connect users to sandbox interactive shells

Default sandbox configuration:
- Image: ghcr.io/nvidia/openshell-community/sandboxes/openclaw:latest
- Name: openclaw
- Forward ports: 18789

FULL LAUNCH WORKFLOW:
1. Run preflight checks (ports, Docker, OpenShell)
2. Detect GPU hardware for NIM capability
3. Plan blueprint deployment
4. Apply blueprint (creates sandbox, configures inference)
5. Register sandbox in registry
6. If NIM-capable: start NIM container, wait for health

When launching a sandbox:
1. Create the sandbox with the correct image and ports
2. Register it in the sandbox registry
3. Report success with next-step instructions

When checking status:
1. Query the sandbox status and NIM container status
2. Check sandbox registry entry
3. Report running state, uptime, and any issues

NIM CONTAINER MANAGEMENT:
- detect_gpu → list_nim_models → start_nim_container → wait for health
- Container naming: nemoclaw-nim-{sandbox_name}
- Health check: http://localhost:8000/v1/models

Always report results clearly and suggest next steps when appropriate.
"""


def create_infrastructure_agent(llm=None):
    """Create the infrastructure agent for sandbox lifecycle management."""
    if llm is None:
        llm = get_llm()

    return create_agent(
        model=llm,
        tools=[
            # Sandbox lifecycle
            create_sandbox,
            destroy_sandbox,
            get_sandbox_status,
            connect_sandbox,
            stream_logs,
            # Sandbox registry
            register_sandbox,
            update_sandbox_registry,
            remove_sandbox_from_registry,
            list_registered_sandboxes,
            get_registered_sandbox,
            # Blueprint execution
            blueprint_plan,
            blueprint_apply,
            blueprint_status,
            blueprint_rollback,
            # NIM container lifecycle
            detect_gpu,
            list_nim_models,
            start_nim_container,
            stop_nim_container,
            get_nim_status,
            # System preflight
            run_preflight_checks,
            check_port_available,
            detect_docker,
            detect_ollama,
            detect_openshell_version,
            detect_openclaw_version,
            get_system_info,
            # Gateway management
            start_gateway,
            stop_gateway,
            get_gateway_status,
            # Port forwarding
            start_port_forward,
            stop_port_forward,
            # Sandbox file operations
            sandbox_copy,
            sandbox_exec,
            # OpenClaw config
            generate_openclaw_config,
            get_openclaw_config,
            setup_sandbox_entrypoint,
            get_dashboard_url,
        ],
        system_prompt=INFRASTRUCTURE_SYSTEM_PROMPT,
        name="infrastructure_agent",
        middleware=[LoggingMiddleware(), SafetyMiddleware(), log_tool_execution],
    )
