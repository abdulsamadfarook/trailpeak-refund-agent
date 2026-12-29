# Copyright 2026 TrailPeak Outfitters (Synthetic Demo)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""TrailPeak Outfitters multi-agent ADK orchestration and App wiring.

Architecture:
- Root Coordinator (``trailpeak_resolution_coordinator``): FAST tier Gemini
  with ``PreloadMemoryTool``, structured constitution, and async background
  memory consolidation. Keeps control of the conversation by invoking the
  read-only ``resolution_analysis_pipeline`` via ``AgentTool``.
- Analysis Pipeline (``resolution_analysis_pipeline``, ``SequentialAgent``):
  1. Parallel Research Stage (``order_and_policy_researcher``, ``ParallelAgent``):
     - ``order_investigation_pipeline`` (``SequentialAgent``): tool-calling
       ``order_investigation_agent`` (FAST) -> typed ``order_summary_agent``
       (LITE, ``output_schema=OrderInvestigationOutput``).
     - ``policy_retrieval_pipeline`` (``SequentialAgent``): tool-calling
       ``policy_retrieval_agent`` (LITE) -> typed ``policy_summary_agent``
       (LITE, ``output_schema=PolicyRetrievalOutput``).
     Tool-calling and ``output_schema`` are intentionally split onto separate
     agents to avoid Gemini tool-call loops on both Vertex AI and AI Studio.
  2. Self-Evaluation Critic Loop (``resolution_quality_loop``, ``LoopAgent``):
     - ``resolution_drafter_agent`` (REASONING / Pro, ``ResolutionDraftOutput``)
     - ``policy_compliance_critic_agent`` (REASONING / Pro,
       ``ComplianceAuditOutput``) with deterministic ``exit_loop_if_compliant``
       callback setting ``actions.escalate = True`` on approval.
- Fulfillment Specialist (``fulfillment_execution_agent``, ``sub_agents``):
  FAST tier Gemini holding HITL-gated financial/logistics tools; attached as a
  sub-agent (not ``AgentTool``) so ADK can pause and resume confirmations.
- App-level AgentOps: ``EventsCompactionConfig`` (token-based summarization via
  LITE model), ``ResumabilityConfig(is_resumable=True)``, runner-wide
  ``TrailPeakGuardrailPlugin``, ``AuditTrailPlugin``,
  ``ReflectAndRetryToolPlugin``, ``LoggingPlugin``, and optional
  ``BigQueryAgentAnalyticsPlugin``.
"""

from __future__ import annotations

import json
import os
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents import (
    Agent,
    BaseAgent,
    InvocationContext,
    LoopAgent,
    ParallelAgent,
    SequentialAgent,
)
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App, ResumabilityConfig
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.events import Event
from google.adk.plugins.bigquery_agent_analytics_plugin import (
    BigQueryAgentAnalyticsPlugin,
    BigQueryLoggerConfig,
)
from google.adk.plugins.logging_plugin import LoggingPlugin
from google.adk.plugins.reflect_retry_tool_plugin import ReflectAndRetryToolPlugin
from google.adk.tools import AgentTool, VertexAiSearchTool
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.genai import types

from app.config import (
    ModelTier,
    build_safety_generate_config,
    get_config,
    route_model_for_task,
)
from app.memory import consolidate_session_memory_async
from app.observability import configure_logging, get_logger
from app.pii_redactor import get_pii_redactor
from app.plugins import AuditTrailPlugin, TrailPeakGuardrailPlugin
from app.prompts import (
    COORDINATOR_DYNAMIC_INSTRUCTION,
    COORDINATOR_STATIC_INSTRUCTION,
    FULFILLMENT_EXECUTION_DYNAMIC_INSTRUCTION,
    FULFILLMENT_EXECUTION_STATIC_INSTRUCTION,
    ORDER_INVESTIGATOR_STATIC_INSTRUCTION,
    ORDER_SUMMARY_DYNAMIC_INSTRUCTION,
    ORDER_SUMMARY_STATIC_INSTRUCTION,
    POLICY_COMPLIANCE_CRITIC_DYNAMIC_INSTRUCTION,
    POLICY_COMPLIANCE_CRITIC_STATIC_INSTRUCTION,
    POLICY_RETRIEVAL_STATIC_INSTRUCTION,
    POLICY_SUMMARY_DYNAMIC_INSTRUCTION,
    POLICY_SUMMARY_STATIC_INSTRUCTION,
    RESOLUTION_DRAFTER_DYNAMIC_INSTRUCTION,
    RESOLUTION_DRAFTER_STATIC_INSTRUCTION,
)
from app.schemas import (
    ComplianceAuditOutput,
    OrderInvestigationOutput,
    PolicyRetrievalOutput,
    ResolutionDraftOutput,
)
from app.tools import (
    calculate_refund_amount,
    check_warranty_eligibility,
    create_replacement_shipment_tool,
    issue_store_credit_tool,
    lookup_order_details,
    process_card_refund_tool,
    search_return_warranty_policies,
)

configure_logging()


async def initialize_session_state(callback_context: CallbackContext) -> None:
    """Initializes expected session state keys on turn 1 to avoid KeyErrors."""
    defaults: dict[str, Any] = {
        "active_order_id": "NONE",
        "active_order_status": "UNKNOWN",
        "customer_tier": "UNKNOWN",
        "verified_max_refund_usd": 0.0,
        "compliance_approved": False,
        "last_resolution_status": "NONE",
    }
    for key, value in defaults.items():
        if key not in callback_context.state:
            callback_context.state[key] = value


async def reset_pipeline_state(callback_context: CallbackContext) -> None:
    """Clears per-analysis keys so a new order never inherits stale audit notes."""
    callback_context.state["order_investigation_notes"] = ""
    callback_context.state["policy_analysis_notes"] = ""
    callback_context.state["order_investigation"] = ""
    callback_context.state["policy_analysis"] = ""
    callback_context.state["resolution_draft"] = ""
    callback_context.state["compliance_audit"] = ""
    callback_context.state["compliance_approved"] = False
    callback_context.state["compliance_loop_exited"] = False


def _build_pipeline_summary_content(state: Any) -> types.Content:
    """Packages the verified, PII-redacted analysis result for the coordinator."""
    payload = get_pii_redactor().redact_payload(
        {
            "compliance_approved": bool(state.get("compliance_approved", False)),
            "resolution_draft": state.get("resolution_draft"),
            "compliance_audit": state.get("compliance_audit"),
            "order_investigation": state.get("order_investigation"),
            "policy_analysis": state.get("policy_analysis"),
        }
    )
    return types.Content(
        role="model",
        parts=[types.Part.from_text(text=json.dumps(payload, default=str))],
    )


async def exit_loop_if_compliant(
    callback_context: CallbackContext,
) -> types.Content | None:
    """Exits the critic LoopAgent deterministically once the draft is approved."""
    audit = callback_context.state.get("compliance_audit")
    if isinstance(audit, str):
        try:
            audit = json.loads(audit)
        except ValueError:
            audit = None
    approved = bool(isinstance(audit, dict) and audit.get("approved") is True)
    callback_context.state["compliance_approved"] = approved
    if approved:
        callback_context.state["compliance_loop_exited"] = True
        callback_context.actions.escalate = True
    return None


class PipelineResultPackagerAgent(BaseAgent):
    """Deterministic final stage emitting the combined, PII-redacted result.

    Placed last in ``resolution_analysis_pipeline`` so ``AgentTool`` does not
    inherit ``policy_compliance_critic_agent``'s ``ComplianceAuditOutput``
    schema and reject the combined resolution package.
    """

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            branch=ctx.branch,
            content=_build_pipeline_summary_content(ctx.session.state),
        )


def _build_policy_tools() -> list[Any]:
    """Builds policy retrieval tools: local vector store + optional Vertex AI Search."""
    tools: list[Any] = [search_return_warranty_policies]
    data_store_id = get_config().vertex_ai_search_data_store_id
    if data_store_id:
        tools.append(VertexAiSearchTool(data_store_id=data_store_id))
    return tools


def create_order_investigation_agent() -> Agent:
    """Creates the FAST-tier tool-calling order investigation agent (no output_schema)."""
    return Agent(
        name="order_investigation_agent",
        model=route_model_for_task(ModelTier.FAST),
        description=(
            "Looks up synthetic TrailPeak order records, checks hardware warranty "
            "eligibility, and computes exact refund and store credit amounts."
        ),
        static_instruction=ORDER_INVESTIGATOR_STATIC_INSTRUCTION,
        instruction="Investigate the customer's order once, then summarize the results.",
        tools=[
            lookup_order_details,
            check_warranty_eligibility,
            calculate_refund_amount,
        ],
        output_key="order_investigation_notes",
        generate_content_config=build_safety_generate_config(temperature=0.0),
    )


def create_order_summary_agent() -> Agent:
    """Creates the LITE-tier structured formatter for OrderInvestigationOutput."""
    return Agent(
        name="order_summary_agent",
        model=route_model_for_task(ModelTier.LITE),
        description="Formats verified order investigation notes into structured JSON.",
        static_instruction=ORDER_SUMMARY_STATIC_INSTRUCTION,
        instruction=ORDER_SUMMARY_DYNAMIC_INSTRUCTION,
        include_contents="none",
        output_schema=OrderInvestigationOutput,
        output_key="order_investigation",
        generate_content_config=build_safety_generate_config(temperature=0.0),
    )


def create_policy_retrieval_agent() -> Agent:
    """Creates the LITE-tier tool-calling policy retrieval agent (no output_schema)."""
    return Agent(
        name="policy_retrieval_agent",
        model=route_model_for_task(ModelTier.LITE),
        description=(
            "Searches TrailPeak's persistent return, refund, restocking fee, "
            "warranty, and supervisor-approval policy knowledge base."
        ),
        static_instruction=POLICY_RETRIEVAL_STATIC_INSTRUCTION,
        instruction="Retrieve all TrailPeak policy passages relevant to the request.",
        tools=_build_policy_tools(),
        output_key="policy_analysis_notes",
        generate_content_config=build_safety_generate_config(temperature=0.0),
    )


def create_policy_summary_agent() -> Agent:
    """Creates the LITE-tier structured formatter for PolicyRetrievalOutput."""
    return Agent(
        name="policy_summary_agent",
        model=route_model_for_task(ModelTier.LITE),
        description="Formats retrieved policy notes into structured JSON.",
        static_instruction=POLICY_SUMMARY_STATIC_INSTRUCTION,
        instruction=POLICY_SUMMARY_DYNAMIC_INSTRUCTION,
        include_contents="none",
        output_schema=PolicyRetrievalOutput,
        output_key="policy_analysis",
        generate_content_config=build_safety_generate_config(temperature=0.0),
    )


def create_resolution_drafter_agent() -> Agent:
    """Creates the REASONING-tier (Pro) resolution synthesizer agent."""
    return Agent(
        name="resolution_drafter_agent",
        model=route_model_for_task(ModelTier.REASONING),
        description=(
            "Synthesizes grounded order investigation and policy findings into a "
            "policy-compliant customer resolution proposal."
        ),
        static_instruction=RESOLUTION_DRAFTER_STATIC_INSTRUCTION,
        instruction=RESOLUTION_DRAFTER_DYNAMIC_INSTRUCTION,
        include_contents="none",
        output_schema=ResolutionDraftOutput,
        output_key="resolution_draft",
        generate_content_config=build_safety_generate_config(temperature=0.2),
    )


def create_policy_compliance_critic_agent() -> Agent:
    """Creates the REASONING-tier (Pro) self-evaluation policy compliance critic."""
    return Agent(
        name="policy_compliance_critic_agent",
        model=route_model_for_task(ModelTier.REASONING),
        description=(
            "Audits drafted resolutions against TrailPeak policy caps, return "
            "windows, HITL supervisor approval gates, and PII hygiene."
        ),
        static_instruction=POLICY_COMPLIANCE_CRITIC_STATIC_INSTRUCTION,
        instruction=POLICY_COMPLIANCE_CRITIC_DYNAMIC_INSTRUCTION,
        include_contents="none",
        output_schema=ComplianceAuditOutput,
        output_key="compliance_audit",
        after_agent_callback=exit_loop_if_compliant,
        generate_content_config=build_safety_generate_config(temperature=0.0),
    )


def create_fulfillment_execution_agent() -> Agent:
    """Creates the FAST-tier execution agent holding HITL-gated action tools."""
    return Agent(
        name="fulfillment_execution_agent",
        model=route_model_for_task(ModelTier.FAST),
        description=(
            "Executes verified card refunds (with Human-in-the-Loop approval for "
            "$100+), store credit vouchers, and replacement shipments."
        ),
        static_instruction=FULFILLMENT_EXECUTION_STATIC_INSTRUCTION,
        instruction=FULFILLMENT_EXECUTION_DYNAMIC_INSTRUCTION,
        tools=[
            process_card_refund_tool,
            issue_store_credit_tool,
            create_replacement_shipment_tool,
        ],
        generate_content_config=build_safety_generate_config(temperature=0.1),
    )


def build_resolution_analysis_pipeline() -> SequentialAgent:
    """Builds the read-only Parallel research -> Loop drafter/critic pipeline."""
    order_investigation_pipeline = SequentialAgent(
        name="order_investigation_pipeline",
        description="Runs order/warranty/refund tools then emits typed OrderInvestigationOutput.",
        sub_agents=[
            create_order_investigation_agent(),
            create_order_summary_agent(),
        ],
    )

    policy_retrieval_pipeline = SequentialAgent(
        name="policy_retrieval_pipeline",
        description="Retrieves policy passages then emits typed PolicyRetrievalOutput.",
        sub_agents=[
            create_policy_retrieval_agent(),
            create_policy_summary_agent(),
        ],
    )

    order_and_policy_researcher = ParallelAgent(
        name="order_and_policy_researcher",
        description=(
            "Concurrently runs order investigation (order details, warranty, "
            "refund math) and TrailPeak policy retrieval."
        ),
        sub_agents=[
            order_investigation_pipeline,
            policy_retrieval_pipeline,
        ],
    )

    resolution_quality_loop = LoopAgent(
        name="resolution_quality_loop",
        description=(
            "Generator-critic self-evaluation loop drafting and auditing "
            "policy-compliant resolutions before communicating with the customer."
        ),
        sub_agents=[
            create_resolution_drafter_agent(),
            create_policy_compliance_critic_agent(),
        ],
        max_iterations=2,
    )

    return SequentialAgent(
        name="resolution_analysis_pipeline",
        description=(
            "Analyzes a TrailPeak order return, refund, or warranty claim end to end: "
            "runs parallel order lookup, warranty check, refund calculation, and policy "
            "retrieval, then drafts and audits a policy-compliant resolution. Pass the "
            "order ID, reported issue, item condition, and customer question."
        ),
        sub_agents=[
            order_and_policy_researcher,
            resolution_quality_loop,
            PipelineResultPackagerAgent(
                name="pipeline_result_packager",
                description="Packages the audited, PII-redacted resolution payload.",
            ),
        ],
        before_agent_callback=reset_pipeline_state,
    )


def build_root_agent() -> Agent:
    """Assembles the full TrailPeak multi-agent coordinator hierarchy."""
    analysis_pipeline_tool = AgentTool(agent=build_resolution_analysis_pipeline())

    return Agent(
        # Must match create_params.root_agent_name in agents-cli-manifest.yaml.
        name="trailpeak_resolution_coordinator",
        model=route_model_for_task(ModelTier.FAST),
        description=(
            "Primary TrailPeak Outfitters coordinator orchestrating parallel order "
            "and policy research, self-evaluated resolution drafting, and "
            "HITL-gated refund or replacement execution."
        ),
        static_instruction=COORDINATOR_STATIC_INSTRUCTION,
        instruction=COORDINATOR_DYNAMIC_INSTRUCTION,
        tools=[
            PreloadMemoryTool(),
            analysis_pipeline_tool,
            search_return_warranty_policies,
        ],
        sub_agents=[
            create_fulfillment_execution_agent(),
        ],
        before_agent_callback=initialize_session_state,
        after_agent_callback=consolidate_session_memory_async,
        generate_content_config=build_safety_generate_config(temperature=0.2),
    )


def _build_plugins() -> list[Any]:
    """Assembles runner-wide AgentOps plugins (guardrails, audit, retry, logging, BQ)."""
    plugins: list[Any] = [
        TrailPeakGuardrailPlugin(),
        AuditTrailPlugin(),
        ReflectAndRetryToolPlugin(
            max_retries=2,
            throw_exception_if_retry_exceeded=False,
        ),
        LoggingPlugin(),
    ]

    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
    dataset_id = os.environ.get("BQ_ANALYTICS_DATASET_ID", "adk_agent_analytics")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
    enable_bq = os.environ.get("ENABLE_BQ_ANALYTICS", "true").lower() in {
        "1",
        "true",
        "yes",
    }

    if project_id and enable_bq:
        try:
            from google.cloud import bigquery

            bq = bigquery.Client(project=project_id)
            bq.create_dataset(f"{project_id}.{dataset_id}", exists_ok=True)
            plugins.append(
                BigQueryAgentAnalyticsPlugin(
                    project_id=project_id,
                    dataset_id=dataset_id,
                    location=location,
                    config=BigQueryLoggerConfig(
                        gcs_bucket_name=os.environ.get("BQ_ANALYTICS_GCS_BUCKET"),
                        connection_id=os.environ.get("BQ_ANALYTICS_CONNECTION_ID"),
                    ),
                )
            )
        except Exception as exc:
            get_logger("trailpeak.app").warning(
                "BigQuery Agent Analytics plugin skipped",
                extra={
                    "event": "bq_analytics_skipped",
                    "error_type": type(exc).__name__,
                },
            )

    return plugins


def build_app() -> App:
    """Constructs the production ADK App with compaction, resumability, and plugins."""
    cfg = get_config()
    coordinator = build_root_agent()
    return App(
        name="app",
        root_agent=coordinator,
        plugins=_build_plugins(),
        events_compaction_config=EventsCompactionConfig(
            token_threshold=cfg.compaction_token_threshold,
            event_retention_size=cfg.compaction_event_retention_size,
            summarizer=LlmEventSummarizer(
                llm=route_model_for_task(ModelTier.LITE)
            ),
        ),
        resumability_config=ResumabilityConfig(is_resumable=True),
    )


app = build_app()
root_agent = app.root_agent
