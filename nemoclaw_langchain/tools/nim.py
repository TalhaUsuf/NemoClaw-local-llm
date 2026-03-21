# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""NIM container lifecycle and GPU detection tools. Ports bin/lib/nim.js.

Handles:
  - Docker pull/run/stop NIM containers with GPU support
  - GPU detection (NVIDIA with VRAM, Apple Silicon)
  - VRAM-based model selection from nim-images catalog
  - Container health polling
"""

from __future__ import annotations

import json
import subprocess
import time

from langchain_core.tools import tool

# NIM model catalog (mirrors bin/lib/nim-images.json)
NIM_MODELS = [
    {"name": "nvidia/nemotron-3-super-120b-a12b",
     "image": "nvcr.io/nim/nvidia/nemotron-3-super-120b-a12b:latest",
     "minGpuMemoryMB": 40960},
    {"name": "nvidia/nemotron-3-nano-30b-a3b",
     "image": "nvcr.io/nim/nvidia/nemotron-3-nano-30b-a3b:latest",
     "minGpuMemoryMB": 8192},
    {"name": "nvidia/llama-3.1-nemotron-70b-instruct",
     "image": "nvcr.io/nim/nvidia/llama-3.1-nemotron-70b-instruct:latest",
     "minGpuMemoryMB": 81920},
    {"name": "nvidia/llama-3.3-nemotron-super-49b-v1",
     "image": "nvcr.io/nim/nvidia/llama-3.3-nemotron-super-49b-v1:latest",
     "minGpuMemoryMB": 24576},
    {"name": "meta/llama-3.1-8b-instruct",
     "image": "nvcr.io/nim/meta/llama-3.1-8b-instruct:latest",
     "minGpuMemoryMB": 16384},
]


def _run_cmd(args: list[str], *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, capture_output=True, text=True, check=False, timeout=timeout)


# ---------------------------------------------------------------------------
# GPU Detection
# ---------------------------------------------------------------------------


@tool
def detect_gpu() -> str:
    """Detect available GPU hardware and VRAM.

    Checks for NVIDIA GPUs (nvidia-smi) and Apple Silicon (system_profiler).
    Returns JSON with type, count, total VRAM, per-GPU VRAM, and NIM capability.
    """
    # Try NVIDIA
    try:
        result = _run_cmd(
            ["nvidia-smi", "--query-gpu=memory.total,name", "--format=csv,noheader,nounits"],
            timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            lines = [l.strip() for l in result.stdout.strip().split("\n") if l.strip()]
            gpus = []
            for line in lines:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    try:
                        vram_mb = int(parts[0])
                    except ValueError:
                        vram_mb = 0
                    gpus.append({"name": parts[1], "vram_mb": vram_mb})

            if gpus:
                total_vram = sum(g["vram_mb"] for g in gpus)
                per_gpu = gpus[0]["vram_mb"] if gpus else 0
                return json.dumps({
                    "type": "nvidia",
                    "count": len(gpus),
                    "gpus": gpus,
                    "totalMemoryMB": total_vram,
                    "perGpuMB": per_gpu,
                    "nimCapable": True,
                })
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Try Apple Silicon
    try:
        result = _run_cmd(["sysctl", "-n", "hw.memsize"], timeout=5)
        if result.returncode == 0 and result.stdout.strip():
            mem_bytes = int(result.stdout.strip())
            mem_mb = mem_bytes // (1024 * 1024)
            return json.dumps({
                "type": "apple",
                "count": 1,
                "totalMemoryMB": mem_mb,
                "perGpuMB": mem_mb,  # unified memory
                "nimCapable": False,
                "note": "Apple Silicon detected. NIM requires NVIDIA GPU.",
            })
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass

    return json.dumps({
        "type": "none",
        "count": 0,
        "totalMemoryMB": 0,
        "perGpuMB": 0,
        "nimCapable": False,
    })


@tool
def list_nim_models(available_vram_mb: int = 0) -> str:
    """List NIM model images and which ones fit in available GPU VRAM.

    Args:
        available_vram_mb: Available GPU VRAM in MB. If 0, shows all models.
    """
    models = []
    for m in NIM_MODELS:
        fits = available_vram_mb >= m["minGpuMemoryMB"] if available_vram_mb > 0 else None
        models.append({
            "name": m["name"],
            "image": m["image"],
            "minGpuMemoryMB": m["minGpuMemoryMB"],
            "fits": fits,
        })
    return json.dumps({"models": models, "available_vram_mb": available_vram_mb})


# ---------------------------------------------------------------------------
# NIM Container Lifecycle
# ---------------------------------------------------------------------------


@tool
def start_nim_container(
    model_name: str = "nvidia/nemotron-3-nano-30b-a3b",
    sandbox_name: str = "openclaw",
    port: int = 8000,
) -> str:
    """Pull and start a NIM container for local inference.

    Runs: docker run -d --gpus all -p PORT:8000 --name nemoclaw-nim-SANDBOX --shm-size 16g IMAGE

    Args:
        model_name: Model ID from the NIM catalog.
        sandbox_name: Sandbox this NIM serves.
        port: Host port to map to container port 8000.
    """
    # Find image
    entry = next((m for m in NIM_MODELS if m["name"] == model_name), None)
    if not entry:
        return json.dumps({"error": f"Unknown NIM model '{model_name}'. Use list_nim_models to see options."})

    container_name = f"nemoclaw-nim-{sandbox_name}"
    image = entry["image"]

    # Remove stale container if exists
    _run_cmd(["docker", "rm", "-f", container_name], timeout=10)

    # Pull image
    pull_result = _run_cmd(["docker", "pull", image], timeout=600)
    if pull_result.returncode != 0:
        return json.dumps({
            "error": f"Failed to pull image: {pull_result.stderr[:200]}",
            "image": image,
        })

    # Run container
    run_result = _run_cmd([
        "docker", "run", "-d",
        "--gpus", "all",
        "-p", f"{port}:8000",
        "--name", container_name,
        "--shm-size", "16g",
        image,
    ], timeout=30)

    if run_result.returncode != 0:
        return json.dumps({
            "error": f"Failed to start container: {run_result.stderr[:200]}",
            "container": container_name,
        })

    return json.dumps({
        "started": True,
        "container": container_name,
        "image": image,
        "port": port,
        "model": model_name,
        "health_url": f"http://localhost:{port}/v1/models",
    })


@tool
def stop_nim_container(sandbox_name: str = "openclaw") -> str:
    """Stop and remove a NIM container.

    Args:
        sandbox_name: Sandbox whose NIM to stop.
    """
    container_name = f"nemoclaw-nim-{sandbox_name}"
    result = _run_cmd(["docker", "rm", "-f", container_name], timeout=30)
    if result.returncode != 0:
        return json.dumps({"error": f"Failed to stop: {result.stderr[:200]}", "container": container_name})
    return json.dumps({"stopped": True, "container": container_name})


@tool
def get_nim_status(sandbox_name: str = "openclaw", port: int = 8000) -> str:
    """Check NIM container status and health.

    Args:
        sandbox_name: Sandbox whose NIM to check.
        port: Port the NIM is running on.
    """
    container_name = f"nemoclaw-nim-{sandbox_name}"

    # Docker inspect
    inspect_result = _run_cmd([
        "docker", "inspect", "--format", "{{.State.Status}}", container_name,
    ], timeout=5)

    container_status = inspect_result.stdout.strip() if inspect_result.returncode == 0 else "not_found"

    # Health check
    healthy = False
    if container_status == "running":
        try:
            import httpx
            with httpx.Client(timeout=5.0) as client:
                resp = client.get(f"http://localhost:{port}/v1/models")
                healthy = resp.status_code == 200
        except Exception:
            pass

    return json.dumps({
        "container": container_name,
        "container_status": container_status,
        "healthy": healthy,
        "port": port,
        "health_url": f"http://localhost:{port}/v1/models",
    })
