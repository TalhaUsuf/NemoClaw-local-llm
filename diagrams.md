# NemoClaw Architecture Diagrams

## Complete Workflow Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              CLI (main.py - Typer)                              │
│  launch │ migrate │ connect │ status │ logs │ eject │ onboard │ chat │ policy   │
└────────────────────────────────────┬────────────────────────────────────────────┘
                                     │ user message
                                     ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR AGENT (create_agent)                             │
│                         name="orchestrator"                                     │
│                                                                                 │
│  ┌─── MIDDLEWARE STACK (executed in order) ──────────────────────────────────┐  │
│  │                                                                           │  │
│  │  ┌─────────────────┐  ┌─────────────────┐  ┌──────────────────────────┐  │  │
│  │  │ LoggingMiddleware│  │ SafetyMiddleware │  │ RateLimitMiddleware      │  │  │
│  │  │                 │  │                 │  │                          │  │  │
│  │  │ before_model:   │  │ after_model:    │  │ before_model:            │  │  │
│  │  │  log msg count  │  │  intercept      │  │  sliding window check    │  │  │
│  │  │                 │  │  destructive    │  │  (30 calls/60s)          │  │  │
│  │  │ after_model:    │  │  tool calls     │  │                          │  │  │
│  │  │  log response   │  │  unless         │  ├──────────────────────────┤  │  │
│  │  │  & tool calls   │  │  confirmed      │  │ StateTrackingMiddleware  │  │  │
│  │  │                 │  │                 │  │                          │  │  │
│  │  │ wrap_tool_call: │  │ jump_to: "end"  │  │ after_model:             │  │  │
│  │  │  log duration   │  │  with warning   │  │  track model_call_count  │  │  │
│  │  └─────────────────┘  └─────────────────┘  │  track tools_invoked     │  │  │
│  │                                             └──────────────────────────┘  │  │
│  └───────────────────────────────────────────────────────────────────────────┘  │
│                                                                                 │
│  ┌─── ReAct LOOP (built into create_agent) ─────────────────────────────────┐  │
│  │                                                                           │  │
│  │   ┌──────────┐    ┌─────────────┐    ┌──────────────┐                    │  │
│  │   │          │    │             │    │              │                    │  │
│  │   │  MODEL   │───▶│  TOOL CALLS │───▶│  TOOL RESULTS│──┐                │  │
│  │   │ (qwen3-  │    │  (decided   │    │  (executed   │  │                │  │
│  │   │  235b)   │    │   by LLM)   │    │   by agent)  │  │                │  │
│  │   │          │    │             │    │              │  │                │  │
│  │   └──────────┘    └─────────────┘    └──────────────┘  │                │  │
│  │        ▲                                               │                │  │
│  │        └───────────────────────────────────────────────┘                │  │
│  │                    loops until stop condition                            │  │
│  └───────────────────────────────────────────────────────────────────────────┘  │
│                                                                                 │
│  ┌─── TOOLS ────────────────────────────────────────────────────────────────┐  │
│  │                                                                           │  │
│  │  DELEGATION TOOLS (invoke sub-agents)     DIRECT TOOLS (read-only)       │  │
│  │  ┌──────────────────────────────────┐     ┌────────────────────────┐     │  │
│  │  │ delegate_to_infrastructure()     │     │ get_blueprint_state()  │     │  │
│  │  │ delegate_to_migration()          │     │ get_sandbox_status()   │     │  │
│  │  │ delegate_to_inference()          │     │ get_inference_status() │     │  │
│  │  │ delegate_to_policy()             │     └────────────────────────┘     │  │
│  │  │ delegate_to_conversational()     │                                    │  │
│  │  └──────────────┬───────────────────┘                                    │  │
│  └─────────────────┼────────────────────────────────────────────────────────┘  │
└────────────────────┼────────────────────────────────────────────────────────────┘
                     │
    ┌────────────────┼────────────────┬─────────────────┬──────────────────┐
    │                │                │                 │                  │
    ▼                ▼                ▼                 ▼                  ▼
┌────────┐    ┌───────────┐    ┌──────────┐    ┌─────────┐    ┌───────────────┐
│INFRA   │    │MIGRATION  │    │INFERENCE │    │POLICY   │    │CONVERSATIONAL │
│AGENT   │    │AGENT      │    │CONFIG    │    │AGENT    │    │AGENT          │
│        │    │           │    │AGENT     │    │         │    │               │
│create_ │    │create_    │    │create_   │    │create_  │    │create_agent() │
│agent() │    │agent()    │    │agent()   │    │agent()  │    │               │
└───┬────┘    └─────┬─────┘    └────┬─────┘    └────┬────┘    └───────┬───────┘
    │               │               │               │                 │
    │ MIDDLEWARE     │ MIDDLEWARE    │ MIDDLEWARE     │ MIDDLEWARE      │ MIDDLEWARE
    │ ┌──────────┐  │ ┌──────────┐ │ ┌──────────┐  │ ┌──────────┐   │ ┌──────────┐
    │ │Logging   │  │ │Logging   │ │ │Logging   │  │ │Logging   │   │ │Logging   │
    │ │Safety    │  │ │Safety    │ │ │Auth      │  │ │          │   │ │          │
    │ │ToolLog   │  │ │ToolLog   │ │ │ToolLog   │  │ │ToolLog   │   │ │ToolLog   │
    │ └──────────┘  │ └──────────┘ │ └──────────┘  │ └──────────┘   │ └──────────┘
    │               │              │               │                 │
    │ ReAct LOOP    │ ReAct LOOP   │ ReAct LOOP    │ ReAct LOOP      │ ReAct LOOP
    │ ┌──────────┐  │ ┌──────────┐ │ ┌──────────┐  │ ┌──────────┐   │ ┌──────────┐
    │ │MODEL ◄──►│  │ │MODEL ◄──►│ │ │MODEL ◄──►│  │ │MODEL ◄──►│   │ │MODEL ◄──►│
    │ │    TOOLS │  │ │    TOOLS │ │ │    TOOLS │  │ │    TOOLS │   │ │    TOOLS │
    │ └──────────┘  │ └──────────┘ │ └──────────┘  │ └──────────┘   │ └──────────┘
    │               │              │               │                 │
    ▼               ▼              ▼               ▼                 ▼
┌────────┐    ┌──────────┐   ┌──────────┐    ┌──────────┐    ┌──────────────┐
│TOOLS:  │    │TOOLS:    │   │TOOLS:    │    │TOOLS:    │    │TOOLS:        │
│        │    │          │   │          │    │          │    │(read-only)   │
│create_ │    │detect_   │   │configure_│    │apply_    │    │get_blueprint_│
│sandbox │    │host_     │   │inference │    │policy    │    │  state       │
│        │    │openclaw  │   │          │    │          │    │              │
│destroy_│    │          │   │validate_ │    │list_     │    │get_sandbox_  │
│sandbox │    │create_   │   │api_key   │    │policies  │    │  status      │
│        │    │migration_│   │          │    │          │    │              │
│get_    │    │snapshot  │   │get_      │    │get_      │    │get_inference_│
│sandbox_│    │          │   │inference_│    │available_│    │  status      │
│status  │    │apply_    │   │status    │    │presets   │    │              │
│        │    │migration │   │          │    └──────────┘    │get_onboard_  │
│connect_│    │          │   │get/save_ │                    │  config      │
│sandbox │    │rollback_ │   │onboard_  │                    └──────────────┘
│        │    │migration │   │config    │
│stream_ │    │          │   │          │
│logs    │    │get/save/ │   │resolve_  │
└───┬────┘    │clear_    │   │endpoint  │
    │         │state     │   │_url      │
    │         └────┬─────┘   └────┬─────┘
    │              │              │
    ▼              ▼              ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                          subprocess.run (never shell=True)                       │
│                                                                                 │
│   openshell sandbox create    openshell sandbox stop     openshell provider     │
│   openshell sandbox status    openshell sandbox remove   openshell inference    │
│   openshell sandbox connect   openshell sandbox cp       openshell policy       │
│   openshell sandbox get       openshell --version                               │
└────────────────────────────────────────────────────────────┬────────────────────┘
                                                             │
                                                             ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           OpenShell Gateway                                     │
│                                                                                 │
│   ┌──────────────┐    ┌────────────────────┐    ┌──────────────────────────┐   │
│   │  Sandbox      │    │  Inference Routing  │    │  Policy Enforcement      │   │
│   │  (container)  │    │  (provider config)  │    │  (network/filesystem)    │   │
│   └──────────────┘    └─────────┬──────────┘    └──────────────────────────┘   │
└─────────────────────────────────┼───────────────────────────────────────────────┘
                                  │
                                  ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                       Production Inference Services                             │
│                                                                                 │
│   ┌──────────────────────────────┐    ┌──────────────────────────────────────┐ │
│   │  LLM: qwen3-235b            │    │  Embedding: Nexus_Embedding_Model    │ │
│   │  http://69.48.159.8:30005/v1 │    │  http://69.48.159.8:30007/v1        │ │
│   │  (OpenAI-compatible)         │    │  (OpenAI-compatible, 1024-dim)       │ │
│   └──────────────────────────────┘    └──────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────────┘
```

## Middleware Execution Order (per agent loop iteration)

```
USER MESSAGE
     │
     ▼
┌─ before_model ──────────────────────────────────────┐
│  1. LoggingMiddleware.before_model  → log msg count  │
│  2. RateLimitMiddleware.before_model → throttle      │
│  3. StateTrackingMiddleware.before_model → init      │
└──────────────────────┬──────────────────────────────┘
                       ▼
              ┌─────────────────┐
              │  LLM CALL       │
              │  (qwen3-235b)   │
              └────────┬────────┘
                       ▼
┌─ after_model ───────────────────────────────────────┐
│  3. StateTrackingMiddleware.after_model → count++    │  ◄── reverse order
│  2. SafetyMiddleware.after_model → check destructive │
│  1. LoggingMiddleware.after_model → log response     │
│                                                      │
│  IF destructive & !confirmed → jump_to: "end"       │
│     (returns warning, skips tool execution)           │
└──────────────────────┬──────────────────────────────┘
                       ▼
┌─ wrap_tool_call ────────────────────────────────────┐
│  log_tool_execution (decorator)                      │
│    → log tool name                                   │
│    → START TIMER                                     │
│    → execute actual tool                             │
│    → log duration                                    │
└──────────────────────┬──────────────────────────────┘
                       ▼
              TOOL RESULT → back to MODEL (ReAct loop)
```

## Parallel Sub-Agent Execution (status example)

```
Orchestrator receives: "Show NemoClaw status"
                │
                ▼
    LLM decides: call both sub-agents
                │
       ┌────────┴────────┐
       ▼                 ▼
 ┌───────────┐    ┌────────────┐
 │ INFRA     │    │ INFERENCE  │     asyncio.gather()
 │ AGENT     │    │ CONFIG     │     (parallel execution)
 │           │    │ AGENT      │
 │ get_      │    │ get_       │
 │ sandbox_  │    │ inference_ │
 │ status()  │    │ status()   │
 └─────┬─────┘    └──────┬─────┘
       │                  │
       └────────┬─────────┘
                ▼
       Combined result
       returned to user
```
