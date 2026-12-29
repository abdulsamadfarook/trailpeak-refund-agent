# TrailPeak Outfitters — Refund, Return & Warranty Resolution Agent

A strictly synthetic, production-structured multi-agent retail support system built with **Google Agent Development Kit (ADK)**, **Vertex AI / Gemini**, **Cloud Run**, **Cloud SQL**, **Cloud DLP**, **OpenTelemetry / Cloud Trace**, **Secret Manager**, and **Terraform**.

> **Synthetic Demo Notice:** TrailPeak Outfitters, all customer records, orders (`ORD-10042891` – `ORD-10042896`), emails, phone numbers, and street addresses in this repository are 100% fictional test fixtures. No real customer data or credentials are stored anywhere in this repository.

---

## Architecture Overview

```mermaid
flowchart TD
    U[Customer / A2A Client] --> API[FastAPI + A2A Server<br/>otel_to_cloud=True + Persistent Sessions]
    API --> PL[Runner Plugins<br/>Guardrails · Audit Intent/Outcome · Retry · Logging · BQ]
    PL --> COORD[trailpeak_resolution_coordinator<br/>gemini-3.8-flash · PreloadMemoryTool · Async Memory]

    COORD -- "AgentTool (keeps control)" --> PIPE[resolution_analysis_pipeline<br/>SequentialAgent]
    PIPE --> PAR[order_and_policy_researcher<br/>ParallelAgent]
    PAR --> INV[order_investigation_agent<br/>gemini-3.8-flash · tools only]
    INV --> INVS[order_summary_agent<br/>gemini-3.5-flash-lite · OrderInvestigationOutput]
    PAR --> POL[policy_retrieval_agent<br/>gemini-3.5-flash-lite · tools only]
    POL --> POLS[policy_summary_agent<br/>gemini-3.5-flash-lite · PolicyRetrievalOutput]

    INV --> TOOLS1[lookup_order_details<br/>check_warranty_eligibility<br/>calculate_refund_amount]
    POL --> STORE[Persistent SQLite TF-IDF Vector Store<br/>+ optional VertexAiSearchTool]

    PIPE --> LOOP[resolution_quality_loop<br/>LoopAgent · max_iterations=2]
    LOOP --> DRAFT[resolution_drafter_agent<br/>gemini-3.1-pro-preview · ResolutionDraftOutput]
    DRAFT --> CRITIC[policy_compliance_critic_agent<br/>gemini-3.1-pro-preview · ComplianceAuditOutput]
    CRITIC -- "approved=false" --> DRAFT
    CRITIC -- "exit_loop_if_compliant()" --> PKG[pipeline_result_packager<br/>BaseAgent · PII-redacted JSON]
    PKG --> COORD

    COORD --> EXEC[fulfillment_execution_agent<br/>gemini-3.8-flash]
    EXEC --> HITL1[process_card_refund<br/>HITL confirmation if >= $100]
    EXEC --> SC[issue_store_credit<br/>HITL confirmation if >= $200]
    EXEC --> HITL2[create_replacement_shipment<br/>HITL confirmation if expedited & >= $150]

    COORD -. "after_agent_callback<br/>asyncio.create_task + PII scrub" .-> MEM[(SqliteMemoryService /<br/>VertexAiMemoryBankService)]
```

---

## AgentOps Architecture Highlights

| Category | Capability | Where It Lives |
| --- | --- | --- |
| **1. Tool & Interface Design** | Comprehensive Google-style docstrings, `verb_object` domain naming, strict Pydantic v2 + `Literal`/`Enum` schemas, guided error recovery dicts + `ReflectAndRetryToolPlugin` | `app/tools.py`, `app/schemas.py`, `app/agent.py` |
| **2. Context & Memory** | Cacheable `static_instruction` constitutions, token-based `EventsCompactionConfig` (`LlmEventSummarizer` on Flash-Lite), persistent `DatabaseSessionService` (Cloud SQL Postgres / SQLite) + TF-IDF policy vector store / Vertex AI Search, non-blocking async memory consolidation (`asyncio.create_task`) + `PreloadMemoryTool` | `app/prompts.py`, `app/agent.py`, `app/app_utils/services.py`, `app/policy_store.py`, `app/memory.py` |
| **3. Orchestration & Logic** | Coordinator + `ParallelAgent` + Generator-Critic `LoopAgent` + Execution Specialist; 3-tier strategic model routing (`gemini-3.5-flash-lite` / `gemini-3.8-flash` / `gemini-3.1-pro-preview`); `TrailPeakGuardrailPlugin` (prompt-injection block, deterministic refund-cap enforcement, Gemini `safety_settings`, optional Model Armor); code-enforced HITL `FunctionTool(..., require_confirmation=...)` + `ResumabilityConfig(is_resumable=True)` | `app/agent.py`, `app/config.py`, `app/plugins.py`, `app/tools.py` |
| **4. Observability & Tracing** | Structured JSON logging (`JsonFormatter` / `StructuredLogHandler` + `LoggingPlugin` + `BigQueryAgentAnalyticsPlugin`); correlated `tool_intent` vs. `tool_outcome` audit logs with latency; OpenTelemetry spans + `CloudTraceSpanExporter` + `otel_to_cloud=True`; active PII redaction via Cloud DLP (`deidentify_content`) + deterministic scrubber across logs, model outputs, and async memory | `app/observability.py`, `app/plugins.py`, `app/pii_redactor.py`, `app/fast_api_app.py` |
| **5. Infrastructure & CI/CD** | ADK golden eval suite (`trailpeak_golden.evalset.json` + `test_config.json` + `AgentEvaluator`), `agents-cli` eval suite with thresholds + PII metric, unit/integration pytest suites, Terraform IaC (Cloud Run, Cloud SQL, Secret Manager, DLP, BigQuery telemetry), GitHub Actions CI/CD, Secret Manager (`access_secret_version`) | `tests/eval/`, `tests/unit/`, `deployment/terraform/`, `.github/workflows/`, `app/secrets.py` |

---

## Synthetic Demo Orders

Use any of these fictional orders to explore different policy paths locally or in ADK Playground:

| Order ID | Item | Price | Delivery Age | Tier | Scenario |
| --- | --- | --- | --- | --- | --- |
| `ORD-10042891` | Alpine Ridge 3-Season Tent | \$289.99 | 12 days | SummitPlus | Defective seam — triggers **HITL supervisor approval** (>= \$100 refund, >= \$200 store credit, or >= \$150 expedited replacement) |
| `ORD-10042892` | TrailLite Merino Hiking Socks | \$42.50 | 8 days | TrailBase | Wrong size — **auto-approved** card refund (< \$100) or 10% bonus store credit |
| `ORD-10042893` | SummitPro Carbon Trekking Poles | \$139.00 | 185 days | SummitPlus | Broken clamp — past 45-day return window; qualifies for **24-month warranty replacement / store credit** |
| `ORD-10042894` | Glacier 800-Fill Down Parka | \$349.00 | 0 days | TrailBase | Already `canceled` — **policy guardrail refusal** |
| `ORD-10042895` | RidgeRunner Hydration Pack 18L | \$78.00 | 48 days | TrailBase | Changed mind (days 31–60) — card refund declined; **75% courtesy store credit** offered |
| `ORD-10042896` | Beacon 600LM Headlamp | \$64.99 | 0 days | SummitPlus | `in_transit` & out-of-stock replacement — **guided error recovery** |

---

## Quick Start

### 1. Prerequisites
- Python 3.11 – 3.13
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- [`agents-cli`](https://github.com/GoogleCloudPlatform/agent-starter-pack) (`uv tool install google-agents-cli`)
- Optional for cloud deploy: Google Cloud SDK (`gcloud`) and Terraform (`>= 1.11`)

### 2. Install & Configure
```bash
cp .env.example .env
# Edit .env with your own GCP project (ADC) or GEMINI_API_KEY (AI Studio).
# Never commit .env!
make install
```

### 3. Run Unit Tests & Linting (Works 100% Offline)
```bash
make lint
make test-unit
```

### 4. Launch Local ADK Playground or FastAPI + A2A Server
```bash
make playground
# or
make serve
```

### 5. Run Automated Evaluations
```bash
# ADK AgentEvaluator against golden evalset + test_config.json thresholds
make eval-adk

# agents-cli eval suite (custom LLM-as-judge + PII leakage gate)
make eval

# Or run the full end-to-end validation workflow (install, lint, unit, smoke, integration, evals)
bash scripts/validate_all.sh --skip-playground
```

---

## Infrastructure & Deployment (Terraform + `agents-cli`)

Single-project GCP deployment (provisions Cloud Run, Cloud SQL Postgres 15, Secret Manager secrets + IAM, Cloud Trace, BigQuery telemetry, and Cloud DLP APIs):

```bash
gcloud config set project <YOUR_GCP_PROJECT_ID>

# Preview Terraform plan
agents-cli infra single-project

# Apply infrastructure
agents-cli infra single-project --apply

# Build & deploy container to Cloud Run with Secret Manager mounts
agents-cli deploy --project <YOUR_GCP_PROJECT_ID>
```

For multi-environment staging/prod pipelines using GitHub Actions and Workload Identity Federation, see `deployment/terraform/cicd/` and `.github/workflows/`:

```bash
agents-cli infra cicd
```

---

## Project Layout

```text
trailpeak-refund-agent/
├── app/
│   ├── agent.py              # Multi-agent ADK hierarchy + App(compaction, resumability, plugins)
│   ├── config.py             # Strategic 3-tier Gemini model routing & safety settings
│   ├── fast_api_app.py       # FastAPI + A2A server with otel_to_cloud=True & persistent storage
│   ├── memory.py             # Async background memory consolidation with PII scrubbing
│   ├── observability.py      # Structured JSON logging, PiiRedactingFilter, Cloud Trace OTel setup
│   ├── pii_redactor.py       # Cloud DLP deidentify_content + deterministic regex scrubber
│   ├── plugins.py            # TrailPeakGuardrailPlugin + AuditTrailPlugin (intent vs outcome)
│   ├── policy_store.py       # Persistent SQLite TF-IDF vector store for TrailPeak policies
│   ├── prompts.py            # Structured constitutions (static_instruction + dynamic state)
│   ├── schemas.py            # Pydantic v2 models & Literal/Enum tool & sub-agent schemas
│   ├── secrets.py            # Google Cloud Secret Manager provider (access_secret_version)
│   ├── synthetic_data.py     # Fictional orders & SQLite idempotent resolution ledger
│   ├── tools.py              # 7 verb_object tools with guided recovery & HITL FunctionTools
│   └── app_utils/
│       ├── a2a.py            # A2A JSON-RPC route attachment
│       └── services.py       # Persistent DatabaseSessionService, SqliteMemoryService/MemoryBank
├── deployment/terraform/     # Single-project & multi-env CI/CD Terraform IaC
├── .github/workflows/        # PR checks (lint + unit + integration + eval), staging, prod
├── scripts/
│   └── validate_all.sh       # End-to-end local validation script (Steps 1-6)
├── tests/
│   ├── unit/                 # Deterministic offline unit tests covering all AgentOps pillars
│   ├── integration/          # In-process streaming & A2A/SSE end-to-end tests
│   ├── eval/                 # ADK golden evalset + test_config.json + agents-cli eval suite
│   └── load_test/            # Locust load test suite
├── Dockerfile
├── Makefile
├── .env.example
└── pyproject.toml
```
