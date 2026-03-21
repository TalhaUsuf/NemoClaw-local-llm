# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blueprint verification and resolution tools. Ports verify.ts and resolve.ts."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import yaml
from langchain_core.tools import tool

from nemoclaw_langchain.config import BLUEPRINTS_DIR, NemoClawConfig


@tool
def verify_blueprint(blueprint_path: str) -> str:
    """Verify blueprint integrity by checking digest and required files. Returns verification result as JSON."""
    bp_path = Path(blueprint_path)
    errors: list[str] = []

    # Check blueprint.yaml exists
    bp_file = bp_path / "blueprint.yaml"
    if not bp_file.exists():
        errors.append(f"blueprint.yaml not found at {bp_path}")
        return json.dumps({"valid": False, "errors": errors})

    # Parse and validate structure
    try:
        with bp_file.open() as f:
            manifest = yaml.safe_load(f)
    except yaml.YAMLError as e:
        errors.append(f"Invalid YAML: {e}")
        return json.dumps({"valid": False, "errors": errors})

    if not isinstance(manifest, dict):
        errors.append("blueprint.yaml must be a YAML mapping")
        return json.dumps({"valid": False, "errors": errors})

    required_fields = ["version", "components"]
    for field in required_fields:
        if field not in manifest:
            errors.append(f"Missing required field: {field}")

    # Verify digest if present
    if "digest" in manifest:
        expected = manifest["digest"]
        content = bp_file.read_bytes()
        # Remove digest line for self-verification
        lines = content.decode().split("\n")
        filtered = "\n".join(l for l in lines if not l.strip().startswith("digest:"))
        actual = hashlib.sha256(filtered.encode()).hexdigest()
        if actual != expected:
            errors.append(f"Digest mismatch: expected {expected}, got {actual}")

    if errors:
        return json.dumps({"valid": False, "errors": errors})
    return json.dumps({"valid": True, "errors": [], "version": manifest.get("version")})


@tool
def check_compatibility(
    blueprint_path: str,
    openshell_version: str = "",
    openclaw_version: str = "",
) -> str:
    """Check version compatibility between blueprint, OpenShell, and OpenClaw. Returns list of compatibility issues."""
    bp_file = Path(blueprint_path) / "blueprint.yaml"
    if not bp_file.exists():
        return json.dumps(["blueprint.yaml not found"])

    with bp_file.open() as f:
        manifest = yaml.safe_load(f)

    issues: list[str] = []

    # Get versions if not provided
    if not openshell_version:
        try:
            result = subprocess.run(
                ["openshell", "--version"], capture_output=True, text=True, timeout=5
            )
            openshell_version = result.stdout.strip() if result.returncode == 0 else "0.0.0"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            openshell_version = "0.0.0"

    if not openclaw_version:
        try:
            result = subprocess.run(
                ["openclaw", "--version"], capture_output=True, text=True, timeout=5
            )
            openclaw_version = result.stdout.strip() if result.returncode == 0 else "0.0.0"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            openclaw_version = "0.0.0"

    min_openshell = manifest.get("min_openshell_version", "0.0.0")
    min_openclaw = manifest.get("min_openclaw_version", "0.0.0")

    if _version_lt(openshell_version, min_openshell):
        issues.append(
            f"OpenShell {openshell_version} < required {min_openshell}"
        )
    if _version_lt(openclaw_version, min_openclaw):
        issues.append(
            f"OpenClaw {openclaw_version} < required {min_openclaw}"
        )

    return json.dumps(issues)


@tool
def resolve_blueprint(
    version: str = "latest",
    registry: str = "ghcr.io/nvidia/nemoclaw-blueprint",
) -> str:
    """Resolve a blueprint version to a local path, using cache if available. Returns JSON with path and version info."""
    # Check local cache first
    if version != "latest":
        cached = BLUEPRINTS_DIR / version
        if cached.exists() and (cached / "blueprint.yaml").exists():
            return json.dumps({
                "local_path": str(cached),
                "version": version,
                "cached": True,
            })

    # For development, check if blueprint exists in repo
    repo_blueprint = Path(__file__).parent.parent.parent / "nemoclaw-blueprint"
    if repo_blueprint.exists() and (repo_blueprint / "blueprint.yaml").exists():
        return json.dumps({
            "local_path": str(repo_blueprint),
            "version": "dev",
            "cached": False,
            "note": "Using local development blueprint",
        })

    return json.dumps({
        "local_path": None,
        "version": version,
        "cached": False,
        "error": f"Blueprint {version} not found locally. Remote fetch not yet implemented.",
    })


def _version_lt(a: str, b: str) -> bool:
    """Simple version comparison (a < b)."""
    try:
        a_parts = [int(x) for x in a.split(".")]
        b_parts = [int(x) for x in b.split(".")]
        return a_parts < b_parts
    except (ValueError, AttributeError):
        return False
