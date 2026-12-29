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

"""Structural AgentOps wiring tests verifying multi-agent graph, routing, and hygiene."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.adk.agents import LoopAgent, ParallelAgent, SequentialAgent
from google.adk.plugins.logging_plugin import LoggingPlugin
from google.adk.plugins.reflect_retry_tool_plugin import ReflectAndRetryToolPlugin
from google.adk.tools import AgentTool, agent_tool

from app.agent import (
    PipelineResultPackagerAgent,
    app,
    build_resolution_analysis_pipeline,
    exit_loop_if_compliant,
    root_agent,
)
from app.plugins import AuditTrailPlugin, TrailPeakGuardrailPlugin


def _walk_agents(agent):
    yield agent
    for child in getattr(agent, "sub_agents", []) or []:
        yield from _walk_agents(child)
    for tool in getattr(agent, "tools", []) or []:
        if isinstance(tool, AgentTool):
            yield from _walk_agents(tool.agent)


def test_app_and_root_agent_contract() -> None:
    assert app.name == "app"
    assert root_agent.name == "trailpeak_resolution_coordinator"
    assert app.events_compaction_config is not None
    assert app.events_compaction_config.token_threshold > 0
    assert app.resumability_config is not None
    assert app.resumability_config.is_resumable is True


def test_multi_agent_patterns_and_strategic_model_routing() -> None:
    all_agents = list(_walk_agents(root_agent))
    by_name = {a.name: a for a in all_agents}

    assert isinstance(by_name["resolution_analysis_pipeline"], SequentialAgent)
    assert isinstance(by_name["order_and_policy_researcher"], ParallelAgent)
    assert isinstance(by_name["resolution_quality_loop"], LoopAgent)
    assert "fulfillment_execution_agent" in {a.name for a in root_agent.sub_agents}

    # Collect distinct Gemini model identifiers across the agent tree.
    models_used = set()
    for a in all_agents:
        model = getattr(a, "model", None)
        if model is not None:
            models_used.add(getattr(model, "model", str(model)))

    assert len(models_used) >= 3, f"Expected 3-tier model routing, got {models_used}"


def test_no_agent_combines_tools_and_output_schema() -> None:
    """Prevents Gemini tool-call loops caused by pairing tools with output_schema."""
    offenders = [
        a.name
        for a in _walk_agents(root_agent)
        if getattr(a, "tools", None) and getattr(a, "output_schema", None) is not None
    ]
    assert not offenders, f"Agents must not combine tools and output_schema: {offenders}"


@pytest.mark.asyncio
async def test_exit_loop_if_compliant_escalates_only_when_approved() -> None:
    rejected_ctx = SimpleNamespace(
        state={"compliance_audit": {"approved": False, "policy_violations": ["missing POL"]}},
        actions=SimpleNamespace(escalate=False),
    )
    assert await exit_loop_if_compliant(rejected_ctx) is None  # type: ignore[arg-type]
    assert rejected_ctx.actions.escalate is False
    assert rejected_ctx.state["compliance_approved"] is False

    approved_ctx = SimpleNamespace(
        state={
            "compliance_audit": {"approved": True, "policy_violations": []},
            "resolution_draft": {"customer_message_draft": "Contact alex@example.com"},
        },
        actions=SimpleNamespace(escalate=False),
    )
    content = await exit_loop_if_compliant(approved_ctx)  # type: ignore[arg-type]
    assert content is None
    assert approved_ctx.actions.escalate is True
    assert approved_ctx.state["compliance_approved"] is True
    assert approved_ctx.state["compliance_loop_exited"] is True


@pytest.mark.asyncio
async def test_pipeline_agent_tool_does_not_inherit_critic_output_schema() -> None:
    """AgentTool must return the combined JSON package without failing ComplianceAuditOutput."""
    pipeline = build_resolution_analysis_pipeline()
    assert agent_tool._get_output_schema(pipeline) is None

    packager = PipelineResultPackagerAgent(name="pipeline_result_packager")
    fake_ctx = SimpleNamespace(
        invocation_id="inv-pkg-1",
        branch=None,
        session=SimpleNamespace(
            state={
                "compliance_approved": True,
                "resolution_draft": {
                    "order_id": "ORD-10042891",
                    "customer_message_draft": "Contact alex@example.com for $289.99.",
                },
                "compliance_audit": {"approved": True},
                "order_investigation": {"order_found": True},
                "policy_analysis": {"applicable_policy_ids": ["POL-HITL-003"]},
            }
        ),
    )
    events = [ev async for ev in packager._run_async_impl(fake_ctx)]  # type: ignore[arg-type]
    assert len(events) == 1
    raw_text = events[0].content.parts[0].text or ""
    assert "alex@example.com" not in raw_text
    parsed = json.loads(raw_text)
    assert parsed["compliance_approved"] is True
    assert parsed["resolution_draft"]["order_id"] == "ORD-10042891"


def test_runner_plugins_wired() -> None:
    plugin_types = {type(p) for p in (app.plugins or [])}
    assert TrailPeakGuardrailPlugin in plugin_types
    assert AuditTrailPlugin in plugin_types
    assert ReflectAndRetryToolPlugin in plugin_types
    assert LoggingPlugin in plugin_types


def test_no_print_statements_in_app_code() -> None:
    app_dir = Path(__file__).resolve().parents[2] / "app"
    offenders: list[str] = []
    for py_file in app_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                offenders.append(f"{py_file.name}:{node.lineno}")
    assert not offenders, f"Found bare print() calls in app/: {offenders}"
