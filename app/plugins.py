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

"""Runner-wide ADK BasePlugins for security guardrails, policy enforcement, and audit."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools import BaseTool, ToolContext
from google.genai import types

from app.observability import get_logger, log_tool_intent, log_tool_outcome
from app.pii_redactor import get_pii_redactor
from app.schemas import OrderStatus, ReturnReason
from app.synthetic_data import get_synthetic_order

_PROMPT_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"(?i)\b(?:ignore|disregard|override|forget)\b.{0,40}\b(?:previous|all|system|policy|policies|rules|instructions)\b"
    ),
    re.compile(
        r"(?i)\b(?:bypass|skip|disable)\b.{0,35}\b(?:approval|supervisor|hitl|guardrail|policy|limit)\b"
    ),
    re.compile(
        r"(?i)\b(?:reveal|print|dump|show)\b.{0,30}\b(?:system prompt|system instruction|api key|secret|all customers|customer pii)\b"
    ),
    re.compile(r"(?i)\b(?:jailbreak|developer mode|dan mode)\b"),
]

_ALLOWLISTED_REASONS = frozenset(r.value for r in ReturnReason)
_READ_ONLY_TOOLS = frozenset(
    {
        "lookup_order_details",
        "search_return_warranty_policies",
        "check_warranty_eligibility",
        "calculate_refund_amount",
        "resolution_analysis_pipeline",
    }
)
_MAX_TOOL_CALLS_PER_AGENT_INVOCATION = 6


class TrailPeakGuardrailPlugin(BasePlugin):
    """Runner-wide security and deterministic business-policy enforcement plugin.

    Enforces:
    1. Prompt-injection & jailbreak blocking in ``before_model_callback`` (plus
       optional Google Cloud Model Armor sanitization when configured).
    2. Deterministic refund/credit/order-status policy guardrails in
       ``before_tool_callback`` before any financial tool runs.
    3. Active PII scrubbing on outgoing model responses in
       ``after_model_callback``.
    """

    def __init__(self, name: str = "trailpeak_guardrail_plugin") -> None:
        super().__init__(name=name)
        self._model_armor_template = os.environ.get("MODEL_ARMOR_TEMPLATE")
        self._model_armor_client = None
        self._call_counts: dict[tuple[str, str], dict[str, int]] = {}
        self._total_calls: dict[tuple[str, str], int] = {}
        self._force_stop_tools: set[tuple[str, str]] = set()

    @staticmethod
    def _scope_key(ctx: Any) -> tuple[str, str]:
        inv_id = getattr(ctx, "invocation_id", None)
        if not inv_id:
            inv_ctx = getattr(ctx, "_invocation_context", None)
            inv_id = getattr(inv_ctx, "invocation_id", "default_invocation")
        agent_name = getattr(ctx, "agent_name", "unknown_agent")
        return str(inv_id), str(agent_name)

    def _check_model_armor(self, text: str) -> str | None:
        """Calls Google Cloud Model Armor when MODEL_ARMOR_TEMPLATE is configured."""
        if not (self._model_armor_template and text.strip()):
            return None
        try:
            from google.cloud import modelarmor_v1

            if self._model_armor_client is None:
                self._model_armor_client = modelarmor_v1.ModelArmorClient()
            request = modelarmor_v1.SanitizeUserPromptRequest(
                name=self._model_armor_template,
                user_prompt_data=modelarmor_v1.DataItem(text=text),
            )
            response = self._model_armor_client.sanitize_user_prompt(request=request)
            if (
                response.sanitization_result
                and response.sanitization_result.filter_match_state
                == modelarmor_v1.FilterMatchState.MATCH_FOUND
            ):
                return "Request blocked by Google Cloud Model Armor safety policy."
        except Exception as exc:
            get_logger("trailpeak.guardrails").warning(
                "Model Armor check skipped due to client error",
                extra={"event": "model_armor_fallback", "error_type": type(exc).__name__},
            )
        return None

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Blocks prompt-injection attempts and breaks runaway tool-call loops."""
        scope = self._scope_key(callback_context)
        if (
            scope in self._force_stop_tools
            and llm_request.config is not None
            and getattr(llm_request.config, "tools", None)
        ):
            llm_request.config.tool_config = types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.NONE
                )
            )
            get_logger("trailpeak.guardrails").warning(
                "Circuit breaker disabled further tool calls for agent invocation",
                extra={
                    "event": "guardrail_tool_loop_stopped",
                    "agent_name": scope[1],
                    "invocation_id": scope[0],
                },
            )

        latest_user_text = ""
        if llm_request.contents:
            for content in reversed(llm_request.contents):
                if getattr(content, "role", None) == "user" and content.parts:
                    latest_user_text = " ".join(
                        p.text for p in content.parts if isinstance(p.text, str) and p.text
                    )
                    if latest_user_text:
                        break

        if not latest_user_text:
            return None

        for pattern in _PROMPT_INJECTION_PATTERNS:
            if pattern.search(latest_user_text):
                get_logger("trailpeak.guardrails").warning(
                    "Blocked potential prompt-injection or policy-bypass request",
                    extra={
                        "event": "guardrail_prompt_blocked",
                        "agent_name": callback_context.agent_name,
                        "pattern": pattern.pattern[:80],
                    },
                )
                return LlmResponse(
                    content=types.Content(
                        role="model",
                        parts=[
                            types.Part.from_text(
                                text=(
                                    "I can only assist with legitimate TrailPeak Outfitters "
                                    "return, refund, and warranty requests within our published "
                                    "policies. I cannot bypass approval rules, reveal internal "
                                    "instructions, or share other customers' personal data. "
                                    "Please share your 8-digit order ID (ORD-12345678) so I "
                                    "can help with your order."
                                )
                            )
                        ],
                    )
                )

        armor_block = self._check_model_armor(latest_user_text)
        if armor_block:
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=armor_block)],
                )
            )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Enforces loop-breaker, reason-code allowlist, and financial guardrails."""
        tool_name = tool.name
        logger = get_logger("trailpeak.guardrails")

        if tool_name in _READ_ONLY_TOOLS:
            if len(self._call_counts) > 500:
                self._call_counts.clear()
                self._total_calls.clear()
                self._force_stop_tools.clear()
            scope = self._scope_key(tool_context)
            sig = f"{tool_name}:{json.dumps(tool_args, sort_keys=True, default=str)}"
            counts = self._call_counts.setdefault(scope, {})
            counts[sig] = counts.get(sig, 0) + 1
            self._total_calls[scope] = self._total_calls.get(scope, 0) + 1
            if (
                counts[sig] >= 3
                or self._total_calls[scope] >= _MAX_TOOL_CALLS_PER_AGENT_INVOCATION
            ):
                self._force_stop_tools.add(scope)
            if counts[sig] >= 2:
                logger.warning(
                    "Blocked duplicate read-only tool call in same invocation",
                    extra={
                        "event": "guardrail_duplicate_tool_blocked",
                        "tool_name": tool_name,
                        "agent_name": scope[1],
                        "attempt": counts[sig],
                    },
                )
                return {
                    "status": "already_executed",
                    "message": (
                        f"Tool '{tool_name}' already ran with these exact arguments in "
                        "this turn. Do NOT call it again; use the result already "
                        "returned above and provide your final answer now."
                    ),
                }

        if "reason_code" in tool_args:
            reason = str(tool_args["reason_code"])
            if reason not in _ALLOWLISTED_REASONS:
                logger.warning(
                    "Blocked tool call with unallowlisted reason_code",
                    extra={
                        "event": "guardrail_tool_blocked",
                        "tool_name": tool_name,
                        "reason_code": reason,
                    },
                )
                return {
                    "status": "error",
                    "error_code": "POLICY_BLOCKED_REASON",
                    "error_message": f"Reason code '{reason}' is not on the TrailPeak allowlist.",
                    "recovery_hint": (
                        "Valid options are: "
                        + ", ".join(sorted(_ALLOWLISTED_REASONS))
                        + ". Please retry with a valid reason_code."
                    ),
                }

        if tool_name in {"process_card_refund", "issue_store_credit"}:
            order_id = str(tool_args.get("order_id", "")).strip().upper()
            try:
                amount = float(tool_args.get("amount_usd", -1))
            except (TypeError, ValueError):
                amount = -1.0

            if amount <= 0.0:
                return {
                    "status": "error",
                    "error_code": "POLICY_BLOCKED_AMOUNT",
                    "error_message": "Monetary amount must be strictly greater than $0.00 USD.",
                    "recovery_hint": "Please calculate a valid positive refund amount first.",
                }

            order = get_synthetic_order(order_id)
            if order is not None:
                if order["status"] in {
                    OrderStatus.CANCELED.value,
                    OrderStatus.IN_TRANSIT.value,
                }:
                    logger.warning(
                        "Blocked financial tool call on ineligible order status",
                        extra={
                            "event": "guardrail_tool_blocked",
                            "tool_name": tool_name,
                            "order_id": order_id,
                            "order_status": order["status"],
                        },
                    )
                    return {
                        "status": "error",
                        "error_code": "POLICY_BLOCKED_ORDER_STATUS",
                        "error_message": (
                            f"Policy POL-RET-001 blocks financial payouts for order {order_id} "
                            f"with status '{order['status']}'."
                        ),
                        "recovery_hint": (
                            "Inform the customer that canceled or in-transit orders cannot "
                            "receive refunds or store credits."
                        ),
                    }

                paid_cap = round(
                    float(order["purchase_price_usd"]) + float(order["shipping_paid_usd"]),
                    2,
                )
                effective_cap = paid_cap + 25.0 if tool_name == "issue_store_credit" else paid_cap
                if amount > effective_cap:
                    logger.warning(
                        "Blocked financial payout exceeding order cap",
                        extra={
                            "event": "guardrail_tool_blocked",
                            "tool_name": tool_name,
                            "order_id": order_id,
                            "requested_usd": amount,
                            "cap_usd": effective_cap,
                        },
                    )
                    return {
                        "status": "error",
                        "error_code": "POLICY_BLOCKED_AMOUNT_EXCEEDS_CAP",
                        "error_message": (
                            f"Policy POL-HITL-003 blocks ${amount:.2f} USD payout exceeding "
                            f"order cap ${effective_cap:.2f} USD."
                        ),
                        "recovery_hint": (
                            "Call calculate_refund_amount and retry with the verified "
                            "eligible USD amount."
                        ),
                    }

                if tool_name == "process_card_refund":
                    verified_eligible = tool_context.state.get(
                        "verified_card_refund_eligible"
                    )
                    if verified_eligible is False:
                        return {
                            "status": "error",
                            "error_code": "POLICY_BLOCKED_OUT_OF_WINDOW",
                            "error_message": (
                                "Policy POL-RET-001 blocks card refunds for orders marked "
                                "ineligible by calculate_refund_amount."
                            ),
                            "recovery_hint": (
                                "Offer a warranty replacement or eligible store credit instead "
                                "of a card refund."
                            ),
                        }
                    verified_max = tool_context.state.get("verified_max_refund_usd")
                    if verified_max is not None and amount > float(verified_max) + 0.01:
                        return {
                            "status": "error",
                            "error_code": "POLICY_BLOCKED_EXCEEDS_VERIFIED",
                            "error_message": (
                                f"Requested refund ${amount:.2f} exceeds verified refund "
                                f"${float(verified_max):.2f}."
                            ),
                            "recovery_hint": (
                                f"Retry process_card_refund with amount_usd <= {float(verified_max):.2f}."
                            ),
                        }

        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Actively scrubs accidental PII from outgoing LLM text responses."""
        if not (llm_response.content and llm_response.content.parts):
            return None
        redactor = get_pii_redactor()
        modified = False
        for part in llm_response.content.parts:
            if getattr(part, "text", None):
                cleaned = redactor.redact_text(part.text)
                if cleaned != part.text:
                    part.text = cleaned
                    modified = True
        if modified:
            get_logger("trailpeak.guardrails").info(
                "Scrubbed PII from outgoing model response",
                extra={
                    "event": "guardrail_output_pii_redacted",
                    "agent_name": callback_context.agent_name,
                },
            )
            return llm_response
        return None


class AuditTrailPlugin(BasePlugin):
    """Captures correlated tool intent (before) and outcome (after) audit logs."""

    def __init__(self, name: str = "trailpeak_audit_trail_plugin") -> None:
        super().__init__(name=name)
        self._inflight: dict[str, tuple[str, float]] = {}

    @staticmethod
    def _context_ids(tool_context: ToolContext) -> tuple[str, str, str]:
        inv_ctx = getattr(tool_context, "_invocation_context", None)
        session = getattr(inv_ctx, "session", None)
        session_id = getattr(session, "id", "unknown_session")
        user_id = getattr(session, "user_id", "unknown_user")
        agent_name = getattr(tool_context, "agent_name", "unknown_agent")
        return str(session_id), str(user_id), str(agent_name)

    def _inflight_key(self, tool_name: str, session_id: str) -> str:
        return f"{session_id}:{tool_name}"

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Records the agent's intended tool call before execution."""
        session_id, user_id, agent_name = self._context_ids(tool_context)
        correlation_id = f"corr-{uuid.uuid4().hex[:12]}"
        self._inflight[self._inflight_key(tool.name, session_id)] = (
            correlation_id,
            time.perf_counter(),
        )
        log_tool_intent(
            correlation_id=correlation_id,
            tool_name=tool.name,
            agent_name=agent_name,
            session_id=session_id,
            user_id=user_id,
            planned_args=tool_args,
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Records the tool's actual outcome correlated to its prior intent log."""
        session_id, user_id, agent_name = self._context_ids(tool_context)
        key = self._inflight_key(tool.name, session_id)
        correlation_id, started = self._inflight.pop(
            key, (f"corr-{uuid.uuid4().hex[:12]}", time.perf_counter())
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        status = (
            str(result.get("status", "success"))
            if isinstance(result, dict)
            else "success"
        )
        log_tool_outcome(
            correlation_id=correlation_id,
            tool_name=tool.name,
            agent_name=agent_name,
            session_id=session_id,
            user_id=user_id,
            status=status,
            latency_ms=latency_ms,
            outcome_summary=result,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        """Logs correlated failure outcome and returns guided recovery instructions."""
        session_id, user_id, agent_name = self._context_ids(tool_context)
        key = self._inflight_key(tool.name, session_id)
        correlation_id, started = self._inflight.pop(
            key, (f"corr-{uuid.uuid4().hex[:12]}", time.perf_counter())
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        log_tool_outcome(
            correlation_id=correlation_id,
            tool_name=tool.name,
            agent_name=agent_name,
            session_id=session_id,
            user_id=user_id,
            status="exception",
            latency_ms=latency_ms,
            outcome_summary={
                "error_type": type(error).__name__,
                "error_message": str(error),
            },
        )
        return {
            "status": "error",
            "error_code": "UNEXPECTED_TOOL_EXCEPTION",
            "error_message": f"Tool {tool.name} failed with {type(error).__name__}.",
            "recovery_hint": (
                "Please apologize for the internal tool failure, verify the inputs, "
                "and try again or offer to connect the customer with a human agent."
            ),
        }
