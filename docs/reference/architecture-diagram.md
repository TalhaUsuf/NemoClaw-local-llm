---
title:
  page: "NemoClaw Architecture Diagram — Complete System Overview"
  nav: "Architecture Diagram"
description: "Visual architecture diagram showing the complete NemoClaw implementation: plugin, blueprint, sandbox, inference routing, and policy enforcement."
keywords: ["nemoclaw architecture diagram", "nemoclaw system design", "nemoclaw components"]
topics: ["generative_ai", "ai_agents"]
tags: ["openclaw", "openshell", "sandboxing", "inference_routing", "blueprints", "architecture"]
content:
  type: reference
  difficulty: intermediate
  audience: ["developer", "engineer"]
status: published
---

<!--
  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  SPDX-License-Identifier: Apache-2.0
-->

# Architecture Diagram

This page provides a complete visual overview of the NemoClaw implementation,
covering all layers from the host CLI down to inference providers.

## Complete System Architecture

The following diagram shows every major component and how they connect.

```{mermaid}
flowchart TB
    subgraph User["User Interface"]
        HOSTCLI["nemoclaw CLI<br/>(bin/nemoclaw.js)"]
        OCLICMD["openclaw nemoclaw &lt;cmd&gt;"]
        SLASH["/nemoclaw chat command"]
    end

    subgraph Plugin["NemoClaw Plugin — TypeScript"]
        direction TB
        INDEX["index.ts<br/>Plugin Registration"]
        CLITS["cli.ts<br/>Commander.js Wiring"]

        subgraph Commands["Commands"]
            LAUNCH["launch.ts<br/>Fresh Bootstrap"]
            MIGRATE["migrate.ts<br/>Host → Sandbox"]
            CONNECT["connect.ts<br/>Interactive Shell"]
            STATUS["status.ts<br/>Health Check"]
            LOGS["logs.ts<br/>Log Streaming"]
            EJECT["eject.ts<br/>Rollback to Host"]
            ONBOARD["onboard.ts<br/>Inference Setup"]
        end

        subgraph BlueprintMgmt["Blueprint Management"]
            RESOLVE["resolve.ts<br/>Version + Cache"]
            FETCH["fetch.ts<br/>OCI / GitHub Download"]
            VERIFY["verify.ts<br/>SHA-256 Digest"]
            EXEC["exec.ts<br/>Subprocess Execution"]
            STATE["state.ts<br/>Run State Persistence"]
        end

        subgraph OnboardMod["Onboarding"]
            CONFIG["config.ts<br/>~/.nemoclaw/config.json"]
            PROMPT["prompt.ts<br/>Interactive Prompts"]
            VALIDATE["validate.ts<br/>API Key Validation"]
        end

        INDEX --> CLITS
        CLITS --> Commands
        CLITS --> OnboardMod
        Commands --> BlueprintMgmt
    end

    subgraph Blueprint["NemoClaw Blueprint — Python"]
        direction TB
        RUNNER["orchestrator/runner.py"]
        PLAN_ACT["plan → apply → status → rollback"]
        MANIFEST["blueprint.yaml<br/>Profiles + Versions"]

        subgraph Policies["Policy Definitions"]
            BASELINE["openclaw-sandbox.yaml<br/>Strict Baseline"]
            subgraph Presets["Optional Presets"]
                TELEGRAM["telegram.yaml"]
                SLACK["slack.yaml"]
                DISCORD["discord.yaml"]
                DOCKER["docker.yaml"]
                HF["huggingface.yaml"]
                NPM_P["npm.yaml"]
            end
        end

        RUNNER --> PLAN_ACT
        RUNNER --> MANIFEST
        RUNNER --> BASELINE
    end

    subgraph OpenShellHost["OpenShell — Host Runtime"]
        OSCLI["openshell CLI"]
        GW["OpenShell Gateway"]

        subgraph SandboxEnv["OpenShell Sandbox"]
            direction TB
            AGENT["OpenClaw Agent<br/>(with NemoClaw plugin)"]

            subgraph Isolation["Security Isolation"]
                LANDLOCK["Landlock LSM<br/>Filesystem Enforcement"]
                SECCOMP["seccomp Filters<br/>Syscall Restriction"]
                NETNS["Network Namespace<br/>Egress Control"]
            end

            subgraph SandboxFS["Filesystem Policy"]
                RW["/sandbox, /tmp<br/>Read-Write"]
                RO["/usr, /lib, /etc<br/>Read-Only"]
            end

            AGENT --- Isolation
            AGENT --- SandboxFS
        end

        OSCLI --> GW
        GW --> SandboxEnv
    end

    subgraph Inference["Inference Providers"]
        NVIDIA_CLOUD["NVIDIA build.nvidia.com<br/>Nemotron 3 Super 120B<br/>(Default)"]
        NCP["NVIDIA NCP<br/>(Enterprise)"]
        NIM["NIM Local<br/>http://nim-service.local:8000<br/>(Experimental)"]
        VLLM["vLLM<br/>http://localhost:8000<br/>(Experimental)"]
    end

    subgraph ExtServices["Allowed External Services"]
        GITHUB["github.com<br/>api.github.com"]
        NPMREG["registry.npmjs.org"]
        ANTHROPIC["api.anthropic.com"]
        OCLAW_SVC["clawhub.com<br/>openclaw.ai"]
        TG["api.telegram.org"]
    end

    %% User → Plugin
    HOSTCLI --> INDEX
    OCLICMD --> INDEX
    SLASH --> INDEX

    %% Plugin → Blueprint
    EXEC -->|subprocess| RUNNER

    %% Blueprint → OpenShell
    PLAN_ACT -->|"openshell sandbox create<br/>openshell provider create<br/>openshell inference set"| OSCLI

    %% Inference routing
    AGENT -->|"Inference Request"| GW
    GW -->|"Route"| NVIDIA_CLOUD
    GW -.->|"Alt Route"| NCP
    GW -.->|"Alt Route"| NIM
    GW -.->|"Alt Route"| VLLM

    %% Network policy
    NETNS -.->|"Allowed Egress"| ExtServices

    %% Styles
    classDef nv fill:#76b900,stroke:#333,color:#fff
    classDef nvLight fill:#e6f2cc,stroke:#76b900,color:#1a1a1a
    classDef nvDark fill:#333,stroke:#76b900,color:#fff
    classDef plugin fill:#1a5276,stroke:#1a5276,color:#fff
    classDef blueprint fill:#6c3483,stroke:#6c3483,color:#fff
    classDef infra fill:#d35400,stroke:#d35400,color:#fff
    classDef security fill:#c0392b,stroke:#c0392b,color:#fff
    classDef external fill:#7f8c8d,stroke:#7f8c8d,color:#fff

    class HOSTCLI,OCLICMD,SLASH nvDark
    class INDEX,CLITS,LAUNCH,MIGRATE,CONNECT,STATUS,LOGS,EJECT,ONBOARD plugin
    class RESOLVE,FETCH,VERIFY,EXEC,STATE plugin
    class CONFIG,PROMPT,VALIDATE plugin
    class RUNNER,PLAN_ACT,MANIFEST,BASELINE blueprint
    class TELEGRAM,SLACK,DISCORD,DOCKER,HF,NPM_P blueprint
    class OSCLI,GW nv
    class AGENT nv
    class LANDLOCK,SECCOMP,NETNS security
    class RW,RO nvLight
    class NVIDIA_CLOUD,NCP,NIM,VLLM infra
    class GITHUB,NPMREG,ANTHROPIC,OCLAW_SVC,TG external

    style User fill:none,stroke:#555,stroke-width:2px,color:#1a1a1a
    style Plugin fill:#eaf2f8,stroke:#1a5276,stroke-width:2px,color:#1a1a1a
    style Commands fill:#d4e6f1,stroke:#1a5276,stroke-width:1px,color:#1a1a1a
    style BlueprintMgmt fill:#d4e6f1,stroke:#1a5276,stroke-width:1px,color:#1a1a1a
    style OnboardMod fill:#d4e6f1,stroke:#1a5276,stroke-width:1px,color:#1a1a1a
    style Blueprint fill:#f4ecf7,stroke:#6c3483,stroke-width:2px,color:#1a1a1a
    style Policies fill:#e8daef,stroke:#6c3483,stroke-width:1px,color:#1a1a1a
    style Presets fill:#d7bde2,stroke:#6c3483,stroke-width:1px,color:#1a1a1a
    style OpenShellHost fill:#f0fff0,stroke:#76b900,stroke-width:2px,color:#1a1a1a
    style SandboxEnv fill:#e6f2cc,stroke:#76b900,stroke-width:2px,color:#1a1a1a
    style Isolation fill:#fadbd8,stroke:#c0392b,stroke-width:1px,color:#1a1a1a
    style SandboxFS fill:#e6f2cc,stroke:#76b900,stroke-width:1px,color:#1a1a1a
    style Inference fill:#fdebd0,stroke:#d35400,stroke-width:2px,color:#1a1a1a
    style ExtServices fill:#f2f3f4,stroke:#7f8c8d,stroke-width:2px,color:#1a1a1a
```

## Inference Request Flow

This diagram traces how an inference request flows from the agent inside the sandbox to the cloud provider and back.

```{mermaid}
sequenceDiagram
    participant Agent as OpenClaw Agent<br/>(Inside Sandbox)
    participant SDK as OpenClaw SDK<br/>(OpenAI-compatible)
    participant GW as OpenShell Gateway<br/>(Host)
    participant Provider as NVIDIA Cloud<br/>(build.nvidia.com)

    Agent->>SDK: completion_api.create(model, messages)
    SDK->>GW: HTTP POST /v1/chat/completions
    Note over GW: Intercept & route<br/>based on provider config
    GW->>Provider: Forward request<br/>(with NVIDIA_API_KEY)
    Provider-->>GW: Streaming response
    GW-->>SDK: Forward response
    SDK-->>Agent: Completion result

    Note over Agent,Provider: Agent is unaware of routing —<br/>inference is transparent
```

## Network Policy Enforcement Flow

This diagram shows what happens when the agent attempts to reach a network endpoint.

```{mermaid}
sequenceDiagram
    participant Agent as OpenClaw Agent
    participant NS as Network Namespace
    participant Policy as Policy Engine
    participant Operator as Operator (TUI)
    participant Ext as External Host

    Agent->>NS: Outbound connection request

    alt Endpoint in allow-list
        NS->>Ext: Connection allowed
        Ext-->>Agent: Response
    else Endpoint not in allow-list
        NS--xAgent: Connection blocked
        NS->>Policy: Log blocked request
        Policy->>Operator: Surface approval request
        alt Operator approves
            Operator->>Policy: Approve endpoint
            Policy->>NS: Hot-reload policy
            Note over NS: Endpoint allowed<br/>for current session
        else Operator denies
            Operator->>Policy: Deny endpoint
            Note over NS: Endpoint remains<br/>blocked
        end
    end
```

## Blueprint Lifecycle

This diagram details the full lifecycle of a blueprint from resolution to sandbox creation.

```{mermaid}
flowchart LR
    subgraph Resolution["1 — Resolve"]
        R1["Check ~/.nemoclaw/blueprints/ cache"]
        R2["Match version constraints<br/>min_openshell, min_openclaw"]
    end

    subgraph Verification["2 — Verify"]
        V1["Compute SHA-256 digest"]
        V2["Compare against expected value"]
    end

    subgraph Planning["3 — Plan"]
        P1["Read blueprint.yaml profile"]
        P2["Check openshell CLI availability"]
        P3["Generate resource plan JSON"]
    end

    subgraph Applying["4 — Apply"]
        A1["openshell sandbox create"]
        A2["openshell provider create"]
        A3["openshell inference set"]
        A4["Save state to runs/"]
    end

    subgraph Running["5 — Running"]
        S1["Agent operational"]
        S2["Monitor via status/logs"]
    end

    Resolution --> Verification --> Planning --> Applying --> Running

    classDef step fill:#e6f2cc,stroke:#76b900,color:#1a1a1a
    class R1,R2,V1,V2,P1,P2,P3,A1,A2,A3,A4,S1,S2 step

    style Resolution fill:#f5faed,stroke:#76b900,stroke-width:2px,color:#1a1a1a
    style Verification fill:#f5faed,stroke:#76b900,stroke-width:2px,color:#1a1a1a
    style Planning fill:#f5faed,stroke:#76b900,stroke-width:2px,color:#1a1a1a
    style Applying fill:#f5faed,stroke:#76b900,stroke-width:2px,color:#1a1a1a
    style Running fill:#f5faed,stroke:#76b900,stroke-width:2px,color:#1a1a1a
```

## Migration and Rollback Workflow

This diagram shows how an existing host OpenClaw installation is migrated into the sandbox and how rollback works.

```{mermaid}
flowchart TB
    subgraph Migrate["Migration: Host → Sandbox"]
        M1["Detect host OpenClaw<br/>~/.openclaw/"]
        M2["Scan state, config,<br/>extensions, skills"]
        M3["Create tar snapshot<br/>preserving symlinks"]
        M4["Save manifest to<br/>~/.nemoclaw/migration/"]
        M5["Blueprint creates sandbox"]
        M6["Copy archives into<br/>/sandbox/.nemoclaw/migration/"]
        M7["Verify paths inside sandbox"]
        M8["Save state with<br/>migrationSnapshot ref"]

        M1 --> M2 --> M3 --> M4 --> M5 --> M6 --> M7 --> M8
    end

    subgraph Eject["Rollback: Sandbox → Host"]
        E1["Read migrationSnapshot<br/>from state"]
        E2["Blueprint rollback<br/>by run-id"]
        E3["openshell sandbox stop"]
        E4["openshell sandbox remove"]
        E5["Restore host OpenClaw<br/>from snapshot"]

        E1 --> E2 --> E3 --> E4 --> E5
    end

    M8 -.->|"openclaw nemoclaw eject"| E1

    classDef migrate fill:#d4e6f1,stroke:#1a5276,color:#1a1a1a
    classDef eject fill:#fadbd8,stroke:#c0392b,color:#1a1a1a

    class M1,M2,M3,M4,M5,M6,M7,M8 migrate
    class E1,E2,E3,E4,E5 eject

    style Migrate fill:#eaf2f8,stroke:#1a5276,stroke-width:2px,color:#1a1a1a
    style Eject fill:#fdedec,stroke:#c0392b,stroke-width:2px,color:#1a1a1a
```

## State and Configuration Layout

This diagram shows all persistent state and configuration files on the host and inside the sandbox.

```{mermaid}
flowchart TB
    subgraph Host["Host Filesystem"]
        direction TB
        HC["~/.nemoclaw/config.json<br/>Onboard config: endpoint, credential, model"]
        HS["~/.nemoclaw/state/nemoclaw.json<br/>Deployment state: run ID, blueprint version,<br/>sandbox name, migration snapshot"]
        HR["~/.nemoclaw/state/runs/&lt;run-id&gt;/plan.json<br/>Blueprint execution result per run"]
        HB["~/.nemoclaw/blueprints/&lt;version&gt;/<br/>Cached blueprint artifacts"]
        HM["~/.nemoclaw/migration/snapshots/<br/>Tar archives of host OpenClaw state"]
    end

    subgraph Sandbox["Sandbox Filesystem (/sandbox/)"]
        direction TB
        SOC[".openclaw/<br/>Agent state, skills, extensions"]
        SNB[".nemoclaw/blueprints/&lt;version&gt;/<br/>Local blueprint copy"]
        SMA[".nemoclaw/migration/archives/<br/>Migrated state archives"]
    end

    subgraph PluginCfg["Plugin Config"]
        PC["openclaw.plugin.json<br/>Plugin metadata & config schema"]
        BY["blueprint.yaml<br/>Profiles, versions, compatibility"]
    end

    HC --> HS
    HS --> HR
    HB -.-> SNB
    HM -.-> SMA

    classDef host fill:#e6f2cc,stroke:#76b900,color:#1a1a1a
    classDef sandbox fill:#d4e6f1,stroke:#1a5276,color:#1a1a1a
    classDef config fill:#fdebd0,stroke:#d35400,color:#1a1a1a

    class HC,HS,HR,HB,HM host
    class SOC,SNB,SMA sandbox
    class PC,BY config

    style Host fill:#f5faed,stroke:#76b900,stroke-width:2px,color:#1a1a1a
    style Sandbox fill:#eaf2f8,stroke:#1a5276,stroke-width:2px,color:#1a1a1a
    style PluginCfg fill:#fef9e7,stroke:#d35400,stroke-width:2px,color:#1a1a1a
```
