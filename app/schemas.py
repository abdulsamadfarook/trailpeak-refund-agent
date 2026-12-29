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

"""Strict Pydantic v2 schemas for tools, state contracts, and sub-agent outputs."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class ReturnReason(StrEnum):
    """Allow-listed customer return and warranty claim reason codes."""

    DEFECTIVE_ITEM = "defective_item"
    DAMAGED_IN_TRANSIT = "damaged_in_transit"
    WRONG_SIZE_OR_FIT = "wrong_size_or_fit"
    NOT_AS_DESCRIBED = "not_as_described"
    CHANGED_MIND = "changed_mind"
    WARRANTY_WEAR_FAILURE = "warranty_wear_failure"


class OrderStatus(StrEnum):
    """Synthetic order fulfillment lifecycle states."""

    DELIVERED = "delivered"
    IN_TRANSIT = "in_transit"
    RETURNED = "returned"
    CANCELED = "canceled"
    REFUNDED = "refunded"


class ResolutionAction(StrEnum):
    """Permitted financial or logistics resolution paths."""

    CARD_REFUND = "card_refund"
    STORE_CREDIT = "store_credit"
    REPLACEMENT_SHIPMENT = "replacement_shipment"
    POLICY_DECLINED = "policy_declined"
    NEEDS_MORE_INFO = "needs_more_info"


class LookupOrderRequest(BaseModel):
    """Validated input for order lookup."""

    order_id: str = Field(
        ...,
        pattern=r"^ORD-\d{8}$",
        description="TrailPeak 8-digit order identifier formatted as ORD-12345678.",
    )


class PolicySearchRequest(BaseModel):
    """Validated input for policy knowledge base search."""

    query: str = Field(
        ...,
        min_length=3,
        max_length=300,
        description="Natural-language question about return, refund, or warranty rules.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=6,
        description="Maximum number of policy passages to retrieve.",
    )


class WarrantyEligibilityRequest(BaseModel):
    """Validated input for warranty eligibility evaluation."""

    order_id: str = Field(
        ...,
        pattern=r"^ORD-\d{8}$",
        description="Order identifier formatted as ORD-12345678.",
    )
    issue_description: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Description of the defect, tear, or hardware failure.",
    )
    reason_code: ReturnReason = Field(
        ...,
        description="Categorized reason code for the warranty or return claim.",
    )


class RefundCalculationRequest(BaseModel):
    """Validated input for computing net refund and restocking fees."""

    order_id: str = Field(
        ...,
        pattern=r"^ORD-\d{8}$",
        description="Order identifier formatted as ORD-12345678.",
    )
    reason_code: ReturnReason = Field(
        ...,
        description="Categorized return reason that controls fee waivers.",
    )
    item_condition: Literal["unopened", "lightly_used", "defective", "heavily_worn"] = (
        Field(
            ...,
            description="Reported physical condition of the returned item.",
        )
    )


class StoreCreditRequest(BaseModel):
    """Validated input for issuing TrailPeak store credit."""

    order_id: str = Field(
        ...,
        pattern=r"^ORD-\d{8}$",
        description="Order identifier formatted as ORD-12345678.",
    )
    amount_usd: float = Field(
        ...,
        gt=0.0,
        le=5000.0,
        description="Store credit amount in USD (must not exceed order total plus bonus).",
    )
    reason_code: ReturnReason = Field(
        ...,
        description="Reason code recorded in the synthetic ledger.",
    )


class CardRefundRequest(BaseModel):
    """Validated input for refunding the original payment card."""

    order_id: str = Field(
        ...,
        pattern=r"^ORD-\d{8}$",
        description="Order identifier formatted as ORD-12345678.",
    )
    amount_usd: float = Field(
        ...,
        gt=0.0,
        le=5000.0,
        description="Refund amount in USD to return to the original payment method.",
    )
    reason_code: ReturnReason = Field(
        ...,
        description="Allow-listed reason code justifying the card refund.",
    )
    justification: str = Field(
        ...,
        min_length=10,
        max_length=400,
        description="Concise policy justification recorded for supervisor audit.",
    )


class ReplacementShipmentRequest(BaseModel):
    """Validated input for creating a replacement shipment."""

    order_id: str = Field(
        ...,
        pattern=r"^ORD-\d{8}$",
        description="Order identifier formatted as ORD-12345678.",
    )
    shipping_speed: Literal["standard", "expedited"] = Field(
        default="standard",
        description="Carrier speed for the replacement order.",
    )
    reason_code: ReturnReason = Field(
        ...,
        description="Allow-listed reason code for the replacement shipment.",
    )


# ---------------------------------------------------------------------------
# Structured Sub-Agent Output Schemas (enforced via ADK output_schema)
# ---------------------------------------------------------------------------


class OrderInvestigationOutput(BaseModel):
    """Structured findings emitted by the order investigation specialist."""

    order_found: bool = Field(
        description="Whether a valid synthetic order record was located."
    )
    order_id: str = Field(description="Evaluated order ID or 'UNKNOWN'.")
    item_name: str = Field(description="Primary item name on the order.")
    order_total_usd: float = Field(ge=0.0, description="Total paid amount in USD.")
    days_since_delivery: int = Field(
        ge=0, description="Elapsed days since order delivery (0 if undelivered)."
    )
    order_status: str = Field(description="Current order status.")
    warranty_eligible: bool = Field(
        description="Whether the item qualifies under warranty coverage."
    )
    calculated_refund_usd: float = Field(
        ge=0.0, description="Eligible refund amount in USD after applicable rules."
    )
    summary: str = Field(description="Concise factual summary grounded in tool outputs.")


class PolicyRetrievalOutput(BaseModel):
    """Structured policy findings emitted by the policy specialist."""

    applicable_policy_ids: list[str] = Field(
        default_factory=list,
        description="IDs of policy documents matching the customer's claim.",
    )
    return_window_days: int = Field(
        ge=0, description="Applicable standard return window in days."
    )
    requires_supervisor_approval: bool = Field(
        description="Whether policy requires human-in-the-loop supervisor approval."
    )
    restocking_fee_applies: bool = Field(
        description="Whether a restocking fee applies under the cited policy."
    )
    policy_summary: str = Field(
        description="Grounded summary of applicable TrailPeak policy rules."
    )


class ResolutionDraftOutput(BaseModel):
    """Structured resolution proposal emitted by the drafter agent."""

    recommended_action: ResolutionAction = Field(
        description="Recommended resolution path grounded in order and policy checks."
    )
    order_id: str = Field(description="Order ID under review.")
    proposed_amount_usd: float = Field(
        ge=0.0, description="Proposed refund or store credit amount in USD."
    )
    requires_human_approval: bool = Field(
        description="True when the action exceeds automated approval thresholds."
    )
    cited_policy_ids: list[str] = Field(
        default_factory=list, description="Policy IDs supporting the resolution."
    )
    customer_message_draft: str = Field(
        description="Clear, empathetic draft response with zero unredacted PII."
    )


class ComplianceAuditOutput(BaseModel):
    """Structured self-evaluation verdict emitted by the policy compliance critic."""

    approved: bool = Field(
        description="True only if the draft satisfies all TrailPeak policy and safety rules."
    )
    policy_violations: list[str] = Field(
        default_factory=list,
        description="Specific policy or factual discrepancies found in the draft.",
    )
    hitl_gate_verified: bool = Field(
        description="True if high-value actions correctly note supervisor approval."
    )
    pii_clean: bool = Field(
        description="True if the draft contains no raw customer email, phone, or address."
    )
    revision_instructions: str = Field(
        description="Actionable fix instructions if approved is False, else 'NONE'."
    )
