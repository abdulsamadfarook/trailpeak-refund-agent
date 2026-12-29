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

"""Domain-specific ADK tools with strict Pydantic validation and guided errors."""

from __future__ import annotations

import uuid
from typing import Any, Literal

from google.adk.tools import FunctionTool, ToolContext
from pydantic import ValidationError

from app.config import get_config
from app.observability import get_tracer
from app.pii_redactor import get_pii_redactor
from app.policy_store import get_policy_store
from app.schemas import (
    CardRefundRequest,
    LookupOrderRequest,
    OrderStatus,
    PolicySearchRequest,
    RefundCalculationRequest,
    ReplacementShipmentRequest,
    ReturnReason,
    StoreCreditRequest,
    WarrantyEligibilityRequest,
)
from app.synthetic_data import get_resolution_ledger, get_synthetic_order

ReasonLiteral = Literal[
    "defective_item",
    "damaged_in_transit",
    "wrong_size_or_fit",
    "not_as_described",
    "changed_mind",
    "warranty_wear_failure",
]
ConditionLiteral = Literal["unopened", "lightly_used", "defective", "heavily_worn"]
ShippingSpeedLiteral = Literal["standard", "expedited"]

_DEFECT_REASONS = frozenset(
    {
        ReturnReason.DEFECTIVE_ITEM,
        ReturnReason.DAMAGED_IN_TRANSIT,
        ReturnReason.NOT_AS_DESCRIBED,
        ReturnReason.WARRANTY_WEAR_FAILURE,
    }
)


def _format_validation_error(exc: ValidationError, hint: str) -> dict[str, Any]:
    """Formats a Pydantic ValidationError into a guided LLM recovery payload."""
    issues = [
        f"{'.'.join(str(loc) for loc in err['loc'])}: {err['msg']}"
        for err in exc.errors()
    ]
    return {
        "status": "error",
        "error_code": "INVALID_INPUT_SCHEMA",
        "error_message": "; ".join(issues),
        "recovery_hint": hint,
    }


def lookup_order_details(order_id: str, tool_context: ToolContext) -> dict[str, Any]:
    """Retrieves synthetic TrailPeak Outfitters order details and prior resolutions.

    Use this tool first whenever a customer references an order number to verify
    the item, purchase price, delivery age, warranty coverage, loyalty tier, and
    any prior refunds or replacement shipments. Contact PII is automatically
    masked before returning to the model.

    Args:
        order_id: The 8-digit TrailPeak order ID formatted as ``ORD-12345678``.

    Returns:
        A dictionary containing ``status`` (``"success"`` or ``"error"``), masked
        order details, prior ledger transactions, or a ``recovery_hint`` guiding
        the assistant on how to recover.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span("tool.lookup_order_details") as span:
        span.set_attribute("trailpeak.order_id", order_id)
        try:
            req = LookupOrderRequest(order_id=order_id.strip().upper())
        except ValidationError as exc:
            return _format_validation_error(
                exc,
                "Please ask the customer to confirm their 8-digit TrailPeak order ID "
                "in the format ORD-12345678 (for example ORD-10042891).",
            )

        try:
            order = get_synthetic_order(req.order_id)
            if order is None:
                return {
                    "status": "error",
                    "error_code": "ORDER_NOT_FOUND",
                    "error_message": f"Order {req.order_id} was not found in TrailPeak records.",
                    "recovery_hint": (
                        "Please ask the customer to double-check their 8-digit order ID "
                        "from their confirmation email and try again."
                    ),
                }

            prior_txns = get_resolution_ledger().get_order_transactions(req.order_id)
            redactor = get_pii_redactor()
            masked_order = redactor.redact_payload(order)

            tool_context.state["active_order_id"] = req.order_id
            tool_context.state["customer_tier"] = order["customer_tier"]
            tool_context.state["active_order_total_usd"] = round(
                order["purchase_price_usd"] + order["shipping_paid_usd"], 2
            )
            tool_context.state["active_order_status"] = order["status"]

            return {
                "status": "success",
                "order": masked_order,
                "prior_resolutions": prior_txns,
            }
        except Exception as exc:
            return {
                "status": "error",
                "error_code": "ORDER_LOOKUP_FAILED",
                "error_message": f"Unable to look up order due to {type(exc).__name__}.",
                "recovery_hint": "Please apologize for the temporary lookup issue and try again.",
            }


def search_return_warranty_policies(query: str, top_k: int = 3) -> dict[str, Any]:
    """Searches TrailPeak's persistent policy knowledge base using vector similarity.

    Use this tool to ground return windows, restocking fees, shipping refund
    rules, hardware warranty terms, store credit bonuses, and supervisor
    approval (Human-in-the-Loop) thresholds before proposing a resolution.

    Args:
        query: A focused natural-language question about TrailPeak policy rules.
        top_k: Maximum number of matching policy passages to return (1 to 6).

    Returns:
        A dictionary with ``status``, matching ``policies`` (each including
        ``policy_id``, ``title``, ``content``, and ``relevance_score``), or a
        ``recovery_hint`` if no relevant policy matched.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span("tool.search_return_warranty_policies") as span:
        span.set_attribute("trailpeak.policy_top_k", top_k)
        try:
            req = PolicySearchRequest(query=query, top_k=top_k)
        except ValidationError as exc:
            return _format_validation_error(
                exc,
                "Please retry with a concise policy search query between 3 and 300 "
                "characters and top_k between 1 and 6.",
            )

        try:
            matches = get_policy_store().search(req.query, top_k=req.top_k)
            if not matches:
                return {
                    "status": "error",
                    "error_code": "NO_POLICY_MATCH",
                    "error_message": "No TrailPeak policy passage exceeded the relevance threshold.",
                    "recovery_hint": (
                        "Please retry with keywords such as 'return window', 'restocking fee', "
                        "'warranty', 'store credit', or 'supervisor approval'."
                    ),
                }
            return {
                "status": "success",
                "policies": matches,
            }
        except Exception as exc:
            return {
                "status": "error",
                "error_code": "POLICY_SEARCH_FAILED",
                "error_message": f"Policy store query failed: {type(exc).__name__}.",
                "recovery_hint": "Please retry the policy lookup or escalate to a human specialist.",
            }


def check_warranty_eligibility(
    order_id: str,
    issue_description: str,
    reason_code: ReasonLiteral,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Evaluates whether an order qualifies for TrailPeak Limited Hardware Warranty.

    Use this tool whenever a customer reports a manufacturing defect, broken
    hardware component, seam tear, zipper failure, or electrical fault—especially
    when the order is past the standard 30/45-day return window.

    Args:
        order_id: The 8-digit TrailPeak order ID formatted as ``ORD-12345678``.
        issue_description: Customer's description of the physical defect or failure.
        reason_code: Categorized claim reason code from the allow-listed enum.

    Returns:
        A dictionary reporting ``warranty_eligible``, ``warranty_window_days``,
        ``permitted_remedies``, ``policy_id``, and recovery hints on error.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span("tool.check_warranty_eligibility") as span:
        span.set_attribute("trailpeak.order_id", order_id)
        try:
            req = WarrantyEligibilityRequest(
                order_id=order_id.strip().upper(),
                issue_description=issue_description,
                reason_code=ReturnReason(reason_code),
            )
        except (ValidationError, ValueError) as exc:
            hint = (
                "Valid options are: defective_item, damaged_in_transit, wrong_size_or_fit, "
                "not_as_described, changed_mind, warranty_wear_failure. Please provide a valid "
                "ORD-######## order ID and defect description."
            )
            if isinstance(exc, ValidationError):
                return _format_validation_error(exc, hint)
            return {
                "status": "error",
                "error_code": "INVALID_REASON_CODE",
                "error_message": str(exc),
                "recovery_hint": hint,
            }

        try:
            order = get_synthetic_order(req.order_id)
            if order is None:
                return {
                    "status": "error",
                    "error_code": "ORDER_NOT_FOUND",
                    "error_message": f"Order {req.order_id} does not exist.",
                    "recovery_hint": "Please ask the customer to confirm their 8-digit order ID.",
                }

            if order["status"] != OrderStatus.DELIVERED.value:
                return {
                    "status": "error",
                    "error_code": "ORDER_NOT_DELIVERED",
                    "error_message": (
                        f"Order {req.order_id} has status '{order['status']}' and cannot "
                        "be evaluated for warranty coverage."
                    ),
                    "recovery_hint": (
                        "Inform the customer that warranty claims apply only to delivered orders "
                        "and check whether they need shipment tracking instead."
                    ),
                }

            warranty_days = order["warranty_months"] * 30
            within_warranty = order["days_since_delivery"] <= warranty_days
            is_covered_reason = req.reason_code in _DEFECT_REASONS
            return_window = 45 if order["customer_tier"] == "SummitPlus" else 30
            within_return_window = order["days_since_delivery"] <= return_window

            eligible = within_warranty and is_covered_reason
            remedies: list[str] = []
            if eligible:
                if order["in_stock_for_replacement"]:
                    remedies.append("free_replacement_shipment")
                remedies.append("full_store_credit")
                if within_return_window:
                    remedies.append("original_card_refund")

            tool_context.state["warranty_eligible"] = eligible
            return {
                "status": "success",
                "order_id": req.order_id,
                "item_name": order["item_name"],
                "warranty_eligible": eligible,
                "days_since_delivery": order["days_since_delivery"],
                "warranty_window_days": warranty_days,
                "within_standard_return_window": within_return_window,
                "permitted_remedies": remedies,
                "policy_id": "POL-WAR-004",
                "notes": (
                    "Eligible under TrailPeak Limited Hardware Warranty."
                    if eligible
                    else "Claim does not qualify for hardware warranty coverage "
                    "(non-defect reason or outside warranty period)."
                ),
            }
        except Exception as exc:
            return {
                "status": "error",
                "error_code": "WARRANTY_CHECK_FAILED",
                "error_message": f"Warranty evaluation failed: {type(exc).__name__}.",
                "recovery_hint": "Please retry checking warranty eligibility.",
            }


def calculate_refund_amount(
    order_id: str,
    reason_code: ReasonLiteral,
    item_condition: ConditionLiteral,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Calculates exact eligible card refund, restocking fee, and store credit offers.

    Always invoke this tool before proposing dollar figures or calling
    ``process_card_refund`` or ``issue_store_credit``. It deterministically applies
    TrailPeak return windows, SummitPlus perks, restocking fees, shipping refunds,
    10% store-credit loyalty bonuses, and the $100.00 supervisor approval gate.

    Args:
        order_id: The 8-digit TrailPeak order ID formatted as ``ORD-12345678``.
        reason_code: Categorized reason code controlling fee and window waivers.
        item_condition: Physical item condition (``unopened``, ``lightly_used``,
            ``defective``, or ``heavily_worn``).

    Returns:
        A dictionary containing ``card_refund_eligible``, ``card_refund_usd``,
        ``restocking_fee_usd``, ``store_credit_offer_usd``,
        ``requires_supervisor_approval``, cited ``policy_ids``, and recovery
        hints if the order cannot be refunded.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span("tool.calculate_refund_amount") as span:
        span.set_attribute("trailpeak.order_id", order_id)
        try:
            req = RefundCalculationRequest(
                order_id=order_id.strip().upper(),
                reason_code=ReturnReason(reason_code),
                item_condition=item_condition,
            )
        except (ValidationError, ValueError) as exc:
            hint = (
                "Please provide a valid ORD-######## order ID, an allow-listed reason_code, "
                "and item_condition in ('unopened', 'lightly_used', 'defective', 'heavily_worn')."
            )
            if isinstance(exc, ValidationError):
                return _format_validation_error(exc, hint)
            return {
                "status": "error",
                "error_code": "INVALID_CALCULATION_INPUT",
                "error_message": str(exc),
                "recovery_hint": hint,
            }

        try:
            order = get_synthetic_order(req.order_id)
            if order is None:
                return {
                    "status": "error",
                    "error_code": "ORDER_NOT_FOUND",
                    "error_message": f"Order {req.order_id} was not found.",
                    "recovery_hint": "Please ask the customer to verify their 8-digit order ID.",
                }

            if order["status"] != OrderStatus.DELIVERED.value:
                return {
                    "status": "error",
                    "error_code": "ORDER_NOT_ELIGIBLE_STATUS",
                    "error_message": (
                        f"Order {req.order_id} is currently '{order['status']}' and is not "
                        "eligible for a return refund."
                    ),
                    "recovery_hint": (
                        "Explain the current order status to the customer. If it is in_transit, "
                        "advise waiting until delivery; if canceled, confirm no charge remains."
                    ),
                }

            is_summit = order["customer_tier"] == "SummitPlus"
            return_window = 45 if is_summit else 30
            days = order["days_since_delivery"]
            price = float(order["purchase_price_usd"])
            shipping = float(order["shipping_paid_usd"])
            is_defect = req.reason_code in _DEFECT_REASONS or req.item_condition == "defective"

            policy_ids = ["POL-RET-001", "POL-FEE-002"]
            restocking_fee = 0.0
            shipping_refund = 0.0
            card_refund_eligible = False
            card_refund_usd = 0.0
            store_credit_offer_usd = 0.0
            explanation = ""

            if days <= return_window:
                if req.item_condition == "heavily_worn" and not is_defect:
                    explanation = (
                        "Heavily worn non-defective items are ineligible for card refunds "
                        "under POL-FEE-002."
                    )
                else:
                    card_refund_eligible = True
                    if req.item_condition == "lightly_used" and not is_defect and not is_summit:
                        restocking_fee = round(price * 0.10, 2)
                    if is_defect:
                        shipping_refund = shipping
                    card_refund_usd = round(price - restocking_fee + shipping_refund, 2)
                    bonus = min(round(card_refund_usd * 0.10, 2), 25.00)
                    store_credit_offer_usd = round(card_refund_usd + bonus, 2)
                    policy_ids.append("POL-CRD-005")
                    explanation = (
                        f"Order is within the {return_window}-day return window. "
                        f"Eligible for ${card_refund_usd:.2f} card refund or "
                        f"${store_credit_offer_usd:.2f} store credit (includes 10% loyalty bonus)."
                    )
            else:
                warranty_days = order["warranty_months"] * 30
                if is_defect and days <= warranty_days:
                    store_credit_offer_usd = round(price, 2)
                    policy_ids.append("POL-WAR-004")
                    explanation = (
                        f"Past the {return_window}-day return window ({days} days since delivery), "
                        "so card refunds are unavailable; however, the defective item qualifies "
                        f"for a free warranty replacement or ${store_credit_offer_usd:.2f} "
                        "full store credit under POL-WAR-004."
                    )
                elif days <= 60 and req.item_condition in {"unopened", "lightly_used"}:
                    store_credit_offer_usd = round(price * 0.75, 2)
                    policy_ids.append("POL-CRD-005")
                    explanation = (
                        f"Order is {days} days past delivery (outside the {return_window}-day "
                        "window). Card refund is unavailable, but a 75% courtesy store credit "
                        f"of ${store_credit_offer_usd:.2f} is available under POL-CRD-005."
                    )
                else:
                    explanation = (
                        f"Order is {days} days past delivery and does not qualify for return "
                        "or courtesy store credit under POL-RET-001."
                    )

            cfg = get_config()
            requires_hitl = card_refund_usd >= cfg.hitl_refund_threshold_usd
            store_credit_requires_hitl = (
                store_credit_offer_usd >= cfg.hitl_store_credit_threshold_usd
            )
            if requires_hitl or store_credit_requires_hitl:
                policy_ids.append("POL-HITL-003")

            tool_context.state["verified_max_refund_usd"] = card_refund_usd
            tool_context.state["verified_max_store_credit_usd"] = store_credit_offer_usd
            tool_context.state["verified_card_refund_eligible"] = card_refund_eligible

            return {
                "status": "success",
                "order_id": req.order_id,
                "customer_tier": order["customer_tier"],
                "return_window_days": return_window,
                "days_since_delivery": days,
                "card_refund_eligible": card_refund_eligible,
                "card_refund_usd": card_refund_usd,
                "restocking_fee_usd": restocking_fee,
                "shipping_refund_usd": shipping_refund,
                "store_credit_offer_usd": store_credit_offer_usd,
                "requires_supervisor_approval": requires_hitl,
                "store_credit_requires_supervisor_approval": store_credit_requires_hitl,
                "policy_ids": policy_ids,
                "explanation": explanation,
            }
        except Exception as exc:
            return {
                "status": "error",
                "error_code": "CALCULATION_FAILED",
                "error_message": f"Refund calculation failed: {type(exc).__name__}.",
                "recovery_hint": "Please retry calculate_refund_amount after verifying order details.",
            }


def needs_supervisor_store_credit_approval(amount_usd: float, **_: Any) -> bool:
    """HITL policy predicate: store credits >= configured threshold ($200) require approval."""
    try:
        return float(amount_usd) >= get_config().hitl_store_credit_threshold_usd
    except (TypeError, ValueError):
        return True


def issue_store_credit(
    order_id: str,
    amount_usd: float,
    reason_code: ReasonLiteral,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Issues a synthetic TrailPeak store credit voucher for an eligible order.

    Use this tool when the customer prefers TrailPeak store credit (including the
    10% bonus within the return window, warranty store credit, or 75% courtesy
    credit for days 31-60). Vouchers of $200.00 USD or greater automatically
    pause for human supervisor confirmation under POL-HITL-003. Persists the
    transaction to prevent duplicate payouts.

    Args:
        order_id: The 8-digit TrailPeak order ID formatted as ``ORD-12345678``.
        amount_usd: Store credit amount in USD (must not exceed eligible offer).
        reason_code: Allow-listed reason code for ledger auditability.

    Returns:
        A dictionary containing ``status``, ``credit_voucher_id``, ``amount_usd``,
        ``supervisor_approved``, or a guided ``recovery_hint`` on errors.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span("tool.issue_store_credit") as span:
        span.set_attribute("trailpeak.order_id", order_id)
        span.set_attribute("trailpeak.amount_usd", float(amount_usd))
        try:
            req = StoreCreditRequest(
                order_id=order_id.strip().upper(),
                amount_usd=amount_usd,
                reason_code=ReturnReason(reason_code),
            )
        except (ValidationError, ValueError) as exc:
            hint = (
                "Please provide a valid ORD-######## order ID, a positive USD amount "
                "within the calculated store credit offer, and a valid reason_code."
            )
            if isinstance(exc, ValidationError):
                return _format_validation_error(exc, hint)
            return {
                "status": "error",
                "error_code": "INVALID_STORE_CREDIT_INPUT",
                "error_message": str(exc),
                "recovery_hint": hint,
            }

        try:
            order = get_synthetic_order(req.order_id)
            if order is None:
                return {
                    "status": "error",
                    "error_code": "ORDER_NOT_FOUND",
                    "error_message": f"Order {req.order_id} was not found.",
                    "recovery_hint": "Please confirm the 8-digit order ID before issuing credit.",
                }

            ledger = get_resolution_ledger()
            existing = ledger.get_order_transactions(req.order_id)
            if existing:
                return {
                    "status": "error",
                    "error_code": "DUPLICATE_RESOLUTION",
                    "error_message": (
                        f"Order {req.order_id} already has a recorded resolution "
                        f"({existing[0]['transaction_id']})."
                    ),
                    "recovery_hint": (
                        "Inform the customer that this order was already resolved and share "
                        "the existing transaction reference."
                    ),
                }

            max_allowed = round(order["purchase_price_usd"] + order["shipping_paid_usd"] + 25.0, 2)
            if req.amount_usd > max_allowed:
                return {
                    "status": "error",
                    "error_code": "AMOUNT_EXCEEDS_CAP",
                    "error_message": (
                        f"Requested store credit ${req.amount_usd:.2f} exceeds maximum "
                        f"permitted cap ${max_allowed:.2f}."
                    ),
                    "recovery_hint": (
                        "Run calculate_refund_amount and retry issue_store_credit with the "
                        "verified store_credit_offer_usd."
                    ),
                }

            # Explicit runtime HITL confirmation verification for high-value store credit.
            credit_threshold = get_config().hitl_store_credit_threshold_usd
            supervisor_approved = False
            if req.amount_usd >= credit_threshold:
                confirmation = getattr(tool_context, "tool_confirmation", None)
                if confirmation is None:
                    tool_context.request_confirmation(
                        hint=(
                            f"Supervisor approval required under POL-HITL-003: approve store "
                            f"credit of ${req.amount_usd:.2f} USD for {req.order_id} "
                            f"({req.reason_code.value})?"
                        ),
                        payload={
                            "order_id": req.order_id,
                            "amount_usd": req.amount_usd,
                            "reason_code": req.reason_code.value,
                        },
                    )
                    return {
                        "status": "pending_approval",
                        "order_id": req.order_id,
                        "amount_usd": req.amount_usd,
                        "policy_id": "POL-HITL-003",
                        "message": (
                            f"Store credit of ${req.amount_usd:.2f} meets or exceeds the "
                            f"${credit_threshold:.2f} automated limit and is paused "
                            "awaiting human supervisor confirmation."
                        ),
                    }
                if not confirmation.confirmed:
                    return {
                        "status": "error",
                        "error_code": "SUPERVISOR_DECLINED",
                        "error_message": (
                            "Human supervisor declined the high-value store credit voucher."
                        ),
                        "recovery_hint": (
                            "Politely inform the customer that the store credit was not "
                            "approved by the supervisor and offer a standard replacement "
                            "shipment or human specialist follow-up instead."
                        ),
                    }
                supervisor_approved = True

            voucher_id = f"SC-{uuid.uuid4().hex[:8].upper()}"
            txn = ledger.record_transaction(
                transaction_id=voucher_id,
                order_id=req.order_id,
                action_type="store_credit",
                amount_usd=req.amount_usd,
                reason_code=req.reason_code.value,
                metadata={
                    "policy_id": "POL-CRD-005",
                    "supervisor_approved": supervisor_approved,
                },
            )
            tool_context.state["last_resolution_status"] = f"store_credit_issued:{voucher_id}"
            return {
                "status": "success",
                "credit_voucher_id": voucher_id,
                "order_id": req.order_id,
                "amount_usd": txn["amount_usd"],
                "supervisor_approved": supervisor_approved,
                "message": (
                    f"Issued TrailPeak store credit voucher {voucher_id} for "
                    f"${txn['amount_usd']:.2f} USD."
                ),
            }
        except Exception as exc:
            return {
                "status": "error",
                "error_code": "STORE_CREDIT_FAILED",
                "error_message": f"Store credit issuance failed: {type(exc).__name__}.",
                "recovery_hint": "Please retry or escalate to a human support supervisor.",
            }


def needs_supervisor_refund_approval(amount_usd: float, **_: Any) -> bool:
    """HITL policy predicate: card refunds >= configured threshold ($100) require approval."""
    try:
        return float(amount_usd) >= get_config().hitl_refund_threshold_usd
    except (TypeError, ValueError):
        return True


def process_card_refund(
    order_id: str,
    amount_usd: float,
    reason_code: ReasonLiteral,
    justification: str,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Processes a synthetic refund back to the customer's original payment card.

    Refunds strictly below $100.00 USD auto-approve when within TrailPeak policy.
    Refunds of $100.00 USD or greater automatically pause for explicit human
    supervisor confirmation via ADK's Human-in-the-Loop confirmation hook.

    Args:
        order_id: The 8-digit TrailPeak order ID formatted as ``ORD-12345678``.
        amount_usd: Refund amount in USD (must not exceed the eligible refund).
        reason_code: Allow-listed return reason code.
        justification: Concise policy justification recorded for supervisor audit.

    Returns:
        A dictionary containing ``status``, ``refund_id``, ``amount_usd``,
        ``payment_last4``, ``supervisor_approved``, or a guided ``recovery_hint``.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span("tool.process_card_refund") as span:
        span.set_attribute("trailpeak.order_id", order_id)
        span.set_attribute("trailpeak.amount_usd", float(amount_usd))
        try:
            req = CardRefundRequest(
                order_id=order_id.strip().upper(),
                amount_usd=amount_usd,
                reason_code=ReturnReason(reason_code),
                justification=justification,
            )
        except (ValidationError, ValueError) as exc:
            hint = (
                "Please provide a valid ORD-######## order ID, positive amount_usd, "
                "valid reason_code, and a policy justification of at least 10 characters."
            )
            if isinstance(exc, ValidationError):
                return _format_validation_error(exc, hint)
            return {
                "status": "error",
                "error_code": "INVALID_REFUND_INPUT",
                "error_message": str(exc),
                "recovery_hint": hint,
            }

        try:
            order = get_synthetic_order(req.order_id)
            if order is None:
                return {
                    "status": "error",
                    "error_code": "ORDER_NOT_FOUND",
                    "error_message": f"Order {req.order_id} was not found.",
                    "recovery_hint": "Please confirm the 8-digit order ID with the customer.",
                }

            if order["status"] != OrderStatus.DELIVERED.value:
                return {
                    "status": "error",
                    "error_code": "ORDER_NOT_REFUNDABLE",
                    "error_message": f"Order {req.order_id} has status '{order['status']}'.",
                    "recovery_hint": "Card refunds are only permitted for delivered orders.",
                }

            max_paid = round(order["purchase_price_usd"] + order["shipping_paid_usd"], 2)
            if req.amount_usd > max_paid:
                return {
                    "status": "error",
                    "error_code": "REFUND_EXCEEDS_ORDER_TOTAL",
                    "error_message": (
                        f"Requested refund ${req.amount_usd:.2f} exceeds total paid "
                        f"${max_paid:.2f}."
                    ),
                    "recovery_hint": (
                        "Run calculate_refund_amount first and retry with an amount less than "
                        f"or equal to ${max_paid:.2f}."
                    ),
                }

            # Explicit runtime HITL confirmation verification for high-value refunds.
            refund_threshold = get_config().hitl_refund_threshold_usd
            supervisor_approved = False
            if req.amount_usd >= refund_threshold:
                confirmation = getattr(tool_context, "tool_confirmation", None)
                if confirmation is None:
                    tool_context.request_confirmation(
                        hint=(
                            f"Supervisor approval required under POL-HITL-003: approve card "
                            f"refund of ${req.amount_usd:.2f} USD for {req.order_id} "
                            f"({req.reason_code.value})?"
                        ),
                        payload={
                            "order_id": req.order_id,
                            "amount_usd": req.amount_usd,
                            "reason_code": req.reason_code.value,
                        },
                    )
                    return {
                        "status": "pending_approval",
                        "order_id": req.order_id,
                        "amount_usd": req.amount_usd,
                        "policy_id": "POL-HITL-003",
                        "message": (
                            f"Card refund of ${req.amount_usd:.2f} exceeds the "
                            f"${refund_threshold:.2f} automated limit and is "
                            "paused awaiting human supervisor confirmation."
                        ),
                    }
                if not confirmation.confirmed:
                    return {
                        "status": "error",
                        "error_code": "SUPERVISOR_DECLINED",
                        "error_message": "Human supervisor declined the high-value card refund.",
                        "recovery_hint": (
                            "Politely inform the customer that the card refund was not approved "
                            "by the supervisor and offer store credit or replacement instead."
                        ),
                    }
                supervisor_approved = True

            ledger = get_resolution_ledger()
            existing = ledger.get_order_transactions(req.order_id)
            if existing:
                return {
                    "status": "error",
                    "error_code": "DUPLICATE_REFUND",
                    "error_message": (
                        f"Order {req.order_id} already has a processed resolution "
                        f"({existing[0]['transaction_id']})."
                    ),
                    "recovery_hint": (
                        "Inform the customer that a resolution has already been processed "
                        "and provide the existing transaction ID."
                    ),
                }

            refund_id = f"RF-{uuid.uuid4().hex[:8].upper()}"
            txn = ledger.record_transaction(
                transaction_id=refund_id,
                order_id=req.order_id,
                action_type="card_refund",
                amount_usd=req.amount_usd,
                reason_code=req.reason_code.value,
                metadata={
                    "payment_last4": order["payment_last4"],
                    "supervisor_approved": supervisor_approved,
                    "justification": get_pii_redactor().redact_text(req.justification),
                },
            )
            tool_context.state["last_resolution_status"] = f"card_refund_processed:{refund_id}"
            return {
                "status": "success",
                "refund_id": refund_id,
                "order_id": req.order_id,
                "amount_usd": txn["amount_usd"],
                "payment_last4": order["payment_last4"],
                "supervisor_approved": supervisor_approved,
                "message": (
                    f"Processed refund {refund_id} of ${txn['amount_usd']:.2f} USD to "
                    f"card ending in {order['payment_last4']}."
                ),
            }
        except Exception as exc:
            return {
                "status": "error",
                "error_code": "REFUND_PROCESSING_FAILED",
                "error_message": f"Refund execution failed: {type(exc).__name__}.",
                "recovery_hint": "Please retry or escalate to billing support.",
            }


def needs_expedited_replacement_approval(
    order_id: str, shipping_speed: str = "standard", **_: Any
) -> bool:
    """HITL policy predicate: expedited replacements for items >= $150 require approval."""
    if shipping_speed != "expedited":
        return False
    order = get_synthetic_order(order_id)
    if order is None:
        return True
    return (
        float(order["purchase_price_usd"])
        >= get_config().hitl_expedited_replacement_threshold_usd
    )


def create_replacement_shipment(
    order_id: str,
    shipping_speed: ShippingSpeedLiteral,
    reason_code: ReasonLiteral,
    tool_context: ToolContext,
) -> dict[str, Any]:
    """Creates a synthetic replacement shipment for an approved defect or warranty claim.

    Standard replacement shipments auto-approve when the item is in stock.
    Expedited replacements for items priced at $150.00 USD or above pause for
    human supervisor confirmation under POL-HITL-003.

    Args:
        order_id: The 8-digit TrailPeak order ID formatted as ``ORD-12345678``.
        shipping_speed: Carrier speed (``"standard"`` or ``"expedited"``).
        reason_code: Allow-listed reason code justifying the replacement.

    Returns:
        A dictionary containing ``status``, ``shipment_id``, ``tracking_number``,
        ``shipping_speed``, or a guided ``recovery_hint`` if out of stock.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span("tool.create_replacement_shipment") as span:
        span.set_attribute("trailpeak.order_id", order_id)
        span.set_attribute("trailpeak.shipping_speed", shipping_speed)
        try:
            req = ReplacementShipmentRequest(
                order_id=order_id.strip().upper(),
                shipping_speed=shipping_speed,
                reason_code=ReturnReason(reason_code),
            )
        except (ValidationError, ValueError) as exc:
            hint = (
                "Please provide a valid ORD-######## order ID, shipping_speed "
                "('standard' or 'expedited'), and a valid reason_code."
            )
            if isinstance(exc, ValidationError):
                return _format_validation_error(exc, hint)
            return {
                "status": "error",
                "error_code": "INVALID_SHIPMENT_INPUT",
                "error_message": str(exc),
                "recovery_hint": hint,
            }

        try:
            order = get_synthetic_order(req.order_id)
            if order is None:
                return {
                    "status": "error",
                    "error_code": "ORDER_NOT_FOUND",
                    "error_message": f"Order {req.order_id} was not found.",
                    "recovery_hint": "Please confirm the 8-digit order ID with the customer.",
                }

            if order["status"] != OrderStatus.DELIVERED.value:
                return {
                    "status": "error",
                    "error_code": "ORDER_NOT_DELIVERED",
                    "error_message": (
                        f"Order {req.order_id} has status '{order['status']}' and cannot "
                        "receive a replacement shipment."
                    ),
                    "recovery_hint": "Inform the customer of the current status before proceeding.",
                }

            if not order["in_stock_for_replacement"]:
                return {
                    "status": "error",
                    "error_code": "OUT_OF_STOCK",
                    "error_message": (
                        f"Item '{order['item_name']}' ({order['sku']}) is currently out of stock."
                    ),
                    "recovery_hint": (
                        "Apologize for the stockout and offer the customer a full store credit "
                        "with 10% loyalty bonus or an eligible card refund instead."
                    ),
                }

            # Explicit runtime HITL confirmation verification for high-value expedited shipments.
            replacement_threshold = get_config().hitl_expedited_replacement_threshold_usd
            supervisor_approved = False
            if (
                req.shipping_speed == "expedited"
                and float(order["purchase_price_usd"]) >= replacement_threshold
            ):
                confirmation = getattr(tool_context, "tool_confirmation", None)
                if confirmation is None:
                    tool_context.request_confirmation(
                        hint=(
                            f"Supervisor approval required under POL-HITL-003: approve "
                            f"expedited replacement shipment for {req.order_id} "
                            f"({order['item_name']}, ${order['purchase_price_usd']:.2f})?"
                        ),
                        payload={
                            "order_id": req.order_id,
                            "shipping_speed": req.shipping_speed,
                            "purchase_price_usd": float(order["purchase_price_usd"]),
                            "reason_code": req.reason_code.value,
                        },
                    )
                    return {
                        "status": "pending_approval",
                        "order_id": req.order_id,
                        "shipping_speed": req.shipping_speed,
                        "policy_id": "POL-HITL-003",
                        "message": (
                            f"Expedited replacement for {order['item_name']} "
                            f"(${order['purchase_price_usd']:.2f}) exceeds the "
                            f"${replacement_threshold:.2f} automated limit "
                            "and is paused awaiting human supervisor confirmation."
                        ),
                    }
                if not confirmation.confirmed:
                    return {
                        "status": "error",
                        "error_code": "SUPERVISOR_DECLINED",
                        "error_message": (
                            "Human supervisor declined the high-value expedited replacement."
                        ),
                        "recovery_hint": (
                            "Politely inform the customer that expedited replacement was declined "
                            "and offer a standard replacement shipment or store credit instead."
                        ),
                    }
                supervisor_approved = True

            ledger = get_resolution_ledger()
            existing = ledger.get_order_transactions(req.order_id)
            if existing:
                return {
                    "status": "error",
                    "error_code": "DUPLICATE_RESOLUTION",
                    "error_message": (
                        f"Order {req.order_id} already has a resolution recorded "
                        f"({existing[0]['transaction_id']})."
                    ),
                    "recovery_hint": "Share the existing resolution ID with the customer.",
                }

            shipment_id = f"SHP-{uuid.uuid4().hex[:8].upper()}"
            tracking_number = f"TPTRK{uuid.uuid4().hex[:10].upper()}"
            ledger.record_transaction(
                transaction_id=shipment_id,
                order_id=req.order_id,
                action_type="replacement_shipment",
                amount_usd=0.0,
                reason_code=req.reason_code.value,
                metadata={
                    "sku": order["sku"],
                    "shipping_speed": req.shipping_speed,
                    "tracking_number": tracking_number,
                    "supervisor_approved": supervisor_approved,
                },
            )
            tool_context.state["last_resolution_status"] = (
                f"replacement_shipped:{shipment_id}"
            )
            return {
                "status": "success",
                "shipment_id": shipment_id,
                "order_id": req.order_id,
                "item_name": order["item_name"],
                "shipping_speed": req.shipping_speed,
                "tracking_number": tracking_number,
                "supervisor_approved": supervisor_approved,
                "message": (
                    f"Created {req.shipping_speed} replacement shipment {shipment_id} "
                    f"(tracking {tracking_number}) for {order['item_name']}."
                ),
            }
        except Exception as exc:
            return {
                "status": "error",
                "error_code": "SHIPMENT_CREATION_FAILED",
                "error_message": f"Replacement shipment failed: {type(exc).__name__}.",
                "recovery_hint": "Please retry or offer store credit as an alternative.",
            }


# Wrapped FunctionTools with code-enforced Human-in-the-Loop confirmation gates.
process_card_refund_tool = FunctionTool(
    process_card_refund,
    require_confirmation=needs_supervisor_refund_approval,
)

issue_store_credit_tool = FunctionTool(
    issue_store_credit,
    require_confirmation=needs_supervisor_store_credit_approval,
)

create_replacement_shipment_tool = FunctionTool(
    create_replacement_shipment,
    require_confirmation=needs_expedited_replacement_approval,
)
