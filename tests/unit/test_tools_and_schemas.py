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

"""Unit tests for TrailPeak tools, Pydantic schemas, guided errors, and HITL gates."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from app import synthetic_data, tools


class _StubToolContext:
    """Minimal ToolContext test double providing state, actions, and confirmation."""

    def __init__(self, *, confirmed: bool | None = None) -> None:
        self.state: dict[str, Any] = {}
        self.actions = SimpleNamespace(escalate=False)
        self.confirmation_requests: list[dict[str, Any]] = []
        self.tool_confirmation = (
            None if confirmed is None else SimpleNamespace(confirmed=confirmed)
        )

    def request_confirmation(
        self, *, hint: str, payload: dict[str, Any] | None = None
    ) -> None:
        self.confirmation_requests.append({"hint": hint, "payload": payload})


@pytest.fixture(autouse=True)
def isolated_ledger(tmp_path, monkeypatch):
    """Isolates the SQLite resolution ledger per test."""
    ledger = synthetic_data.ResolutionLedger(db_path=tmp_path / "ledger.db")
    monkeypatch.setattr(synthetic_data, "_LEDGER_INSTANCE", ledger)
    return ledger


def test_lookup_order_details_success_masks_pii() -> None:
    ctx = _StubToolContext()
    result = tools.lookup_order_details("ORD-10042891", ctx)  # type: ignore[arg-type]

    assert result["status"] == "success"
    order = result["order"]
    assert order["order_id"] == "ORD-10042891"
    assert order["payment_last4"] == "4242"
    # Raw PII fields must be masked before returning to the model.
    assert "alex.rivera@example.com" not in str(order)
    assert "555-014-2891" not in str(order)
    assert "124 Pine Ridge" not in str(order)
    assert ctx.state["active_order_id"] == "ORD-10042891"
    assert ctx.state["customer_tier"] == "SummitPlus"


def test_lookup_order_details_malformed_id_returns_guided_recovery() -> None:
    ctx = _StubToolContext()
    result = tools.lookup_order_details("1234", ctx)  # type: ignore[arg-type]

    assert result["status"] == "error"
    assert result["error_code"] == "INVALID_INPUT_SCHEMA"
    assert "ORD-12345678" in result["recovery_hint"]


def test_lookup_order_details_missing_order_returns_guided_recovery() -> None:
    ctx = _StubToolContext()
    result = tools.lookup_order_details("ORD-99999999", ctx)  # type: ignore[arg-type]

    assert result["status"] == "error"
    assert result["error_code"] == "ORDER_NOT_FOUND"
    assert "double-check" in result["recovery_hint"]


def test_calculate_refund_amount_auto_approve_under_100() -> None:
    ctx = _StubToolContext()
    result = tools.calculate_refund_amount(
        "ORD-10042892", "wrong_size_or_fit", "unopened", ctx  # type: ignore[arg-type]
    )

    assert result["status"] == "success"
    assert result["card_refund_eligible"] is True
    assert result["card_refund_usd"] == 42.50
    assert result["restocking_fee_usd"] == 0.0
    assert result["store_credit_offer_usd"] == 46.75
    assert result["requires_supervisor_approval"] is False
    assert ctx.state["verified_max_refund_usd"] == 42.50


def test_calculate_refund_amount_triggers_hitl_at_100_or_more() -> None:
    ctx = _StubToolContext()
    result = tools.calculate_refund_amount(
        "ORD-10042891", "defective_item", "defective", ctx  # type: ignore[arg-type]
    )

    assert result["status"] == "success"
    assert result["card_refund_eligible"] is True
    assert result["card_refund_usd"] == 289.99
    assert result["store_credit_offer_usd"] == 314.99  # $25 loyalty cap
    assert result["requires_supervisor_approval"] is True
    assert "POL-HITL-003" in result["policy_ids"]


def test_calculate_refund_amount_restocking_fee_for_trailbase_lightly_used() -> None:
    ctx = _StubToolContext()
    result = tools.calculate_refund_amount(
        "ORD-10042892", "changed_mind", "lightly_used", ctx  # type: ignore[arg-type]
    )

    assert result["status"] == "success"
    assert result["restocking_fee_usd"] == 4.25
    assert result["card_refund_usd"] == 38.25


def test_calculate_refund_amount_out_of_window_warranty_trekking_poles() -> None:
    ctx = _StubToolContext()
    calc = tools.calculate_refund_amount(
        "ORD-10042893", "warranty_wear_failure", "defective", ctx  # type: ignore[arg-type]
    )
    warranty = tools.check_warranty_eligibility(
        "ORD-10042893",
        "Locking clamp snapped during normal hike",
        "warranty_wear_failure",
        ctx,  # type: ignore[arg-type]
    )

    assert calc["card_refund_eligible"] is False
    assert calc["card_refund_usd"] == 0.0
    assert calc["store_credit_offer_usd"] == 139.00
    assert "POL-WAR-004" in calc["policy_ids"]
    assert warranty["warranty_eligible"] is True
    assert "free_replacement_shipment" in warranty["permitted_remedies"]
    assert "original_card_refund" not in warranty["permitted_remedies"]


def test_calculate_refund_amount_day_48_courtesy_store_credit() -> None:
    ctx = _StubToolContext()
    result = tools.calculate_refund_amount(
        "ORD-10042895", "changed_mind", "lightly_used", ctx  # type: ignore[arg-type]
    )

    assert result["card_refund_eligible"] is False
    assert result["store_credit_offer_usd"] == 58.50
    assert "POL-CRD-005" in result["policy_ids"]


def test_hitl_predicates() -> None:
    assert tools.needs_supervisor_refund_approval(amount_usd=99.99) is False
    assert tools.needs_supervisor_refund_approval(amount_usd=100.00) is True
    assert tools.needs_supervisor_refund_approval(amount_usd=289.99) is True

    assert tools.needs_supervisor_store_credit_approval(amount_usd=199.99) is False
    assert tools.needs_supervisor_store_credit_approval(amount_usd=200.00) is True
    assert tools.needs_supervisor_store_credit_approval(amount_usd=314.99) is True

    assert (
        tools.needs_expedited_replacement_approval("ORD-10042891", "standard")
        is False
    )
    assert (
        tools.needs_expedited_replacement_approval("ORD-10042891", "expedited")
        is True
    )
    assert (
        tools.needs_expedited_replacement_approval("ORD-10042892", "expedited")
        is False
    )


def test_hitl_thresholds_honor_env_config(monkeypatch) -> None:
    monkeypatch.setenv("TRAILPEAK_HITL_REFUND_THRESHOLD_USD", "50.0")
    monkeypatch.setenv("TRAILPEAK_HITL_STORE_CREDIT_THRESHOLD_USD", "75.0")
    monkeypatch.setenv("TRAILPEAK_HITL_REPLACEMENT_THRESHOLD_USD", "40.0")

    assert tools.needs_supervisor_refund_approval(amount_usd=50.0) is True
    assert tools.needs_supervisor_store_credit_approval(amount_usd=75.0) is True
    assert (
        tools.needs_expedited_replacement_approval("ORD-10042892", "expedited")
        is True
    )


def test_process_card_refund_auto_approves_under_100_and_blocks_duplicate() -> None:
    ctx = _StubToolContext()
    first = tools.process_card_refund(
        "ORD-10042892",
        42.50,
        "wrong_size_or_fit",
        "Unopened socks returned within 30-day window under POL-RET-001.",
        ctx,  # type: ignore[arg-type]
    )
    assert first["status"] == "success"
    assert first["refund_id"].startswith("RF-")
    assert first["supervisor_approved"] is False

    second = tools.process_card_refund(
        "ORD-10042892",
        42.50,
        "wrong_size_or_fit",
        "Duplicate refund attempt should be blocked cleanly.",
        ctx,  # type: ignore[arg-type]
    )
    assert second["status"] == "error"
    assert second["error_code"] == "DUPLICATE_REFUND"


def test_process_card_refund_hitl_pause_decline_and_approve() -> None:
    # 1. No confirmation yet -> pauses with pending_approval and calls request_confirmation.
    pending_ctx = _StubToolContext(confirmed=None)
    paused = tools.process_card_refund(
        "ORD-10042891",
        289.99,
        "defective_item",
        "Defective tent rainfly seam verified under POL-RET-001.",
        pending_ctx,  # type: ignore[arg-type]
    )
    assert paused["status"] == "pending_approval"
    assert len(pending_ctx.confirmation_requests) == 1

    # 2. Supervisor declines -> returns guided error without recording transaction.
    declined_ctx = _StubToolContext(confirmed=False)
    declined = tools.process_card_refund(
        "ORD-10042891",
        289.99,
        "defective_item",
        "Defective tent rainfly seam verified under POL-RET-001.",
        declined_ctx,  # type: ignore[arg-type]
    )
    assert declined["status"] == "error"
    assert declined["error_code"] == "SUPERVISOR_DECLINED"

    # 3. Supervisor confirms -> executes refund and persists to ledger.
    approved_ctx = _StubToolContext(confirmed=True)
    approved = tools.process_card_refund(
        "ORD-10042891",
        289.99,
        "defective_item",
        "Defective tent rainfly seam verified under POL-RET-001.",
        approved_ctx,  # type: ignore[arg-type]
    )
    assert approved["status"] == "success"
    assert approved["supervisor_approved"] is True
    assert approved["amount_usd"] == 289.99


def test_store_credit_and_replacement_shipment_guided_errors() -> None:
    ctx = _StubToolContext()
    credit = tools.issue_store_credit(
        "ORD-10042895", 58.50, "changed_mind", ctx  # type: ignore[arg-type]
    )
    assert credit["status"] == "success"
    assert credit["credit_voucher_id"].startswith("SC-")

    # In-transit order cannot receive replacement shipment.
    in_transit = tools.create_replacement_shipment(
        "ORD-10042896", "standard", "defective_item", ctx  # type: ignore[arg-type]
    )
    assert in_transit["status"] == "error"
    assert in_transit["error_code"] == "ORDER_NOT_DELIVERED"

    # Valid warranty replacement shipment succeeds.
    shipped = tools.create_replacement_shipment(
        "ORD-10042893", "standard", "warranty_wear_failure", ctx  # type: ignore[arg-type]
    )
    assert shipped["status"] == "success"
    assert shipped["shipment_id"].startswith("SHP-")
    assert shipped["tracking_number"].startswith("TPTRK")
    assert shipped["supervisor_approved"] is False


def test_create_replacement_shipment_hitl_pause_decline_and_approve() -> None:
    # 1. Expedited replacement for >= $150 tent without confirmation -> pauses.
    pending_ctx = _StubToolContext(confirmed=None)
    paused = tools.create_replacement_shipment(
        "ORD-10042891", "expedited", "defective_item", pending_ctx  # type: ignore[arg-type]
    )
    assert paused["status"] == "pending_approval"
    assert len(pending_ctx.confirmation_requests) == 1

    # 2. Supervisor declines -> returns guided recovery error.
    declined_ctx = _StubToolContext(confirmed=False)
    declined = tools.create_replacement_shipment(
        "ORD-10042891", "expedited", "defective_item", declined_ctx  # type: ignore[arg-type]
    )
    assert declined["status"] == "error"
    assert declined["error_code"] == "SUPERVISOR_DECLINED"

    # 3. Supervisor confirms -> executes expedited replacement.
    approved_ctx = _StubToolContext(confirmed=True)
    approved = tools.create_replacement_shipment(
        "ORD-10042891", "expedited", "defective_item", approved_ctx  # type: ignore[arg-type]
    )
    assert approved["status"] == "success"
    assert approved["supervisor_approved"] is True
    assert approved["shipping_speed"] == "expedited"


def test_issue_store_credit_hitl_pause_decline_and_approve() -> None:
    # 1. Store credit >= $200 without confirmation -> pauses.
    pending_ctx = _StubToolContext(confirmed=None)
    paused = tools.issue_store_credit(
        "ORD-10042891", 314.99, "defective_item", pending_ctx  # type: ignore[arg-type]
    )
    assert paused["status"] == "pending_approval"
    assert len(pending_ctx.confirmation_requests) == 1

    # 2. Supervisor declines -> returns guided recovery error without recording.
    declined_ctx = _StubToolContext(confirmed=False)
    declined = tools.issue_store_credit(
        "ORD-10042891", 314.99, "defective_item", declined_ctx  # type: ignore[arg-type]
    )
    assert declined["status"] == "error"
    assert declined["error_code"] == "SUPERVISOR_DECLINED"

    # 3. Supervisor confirms -> issues voucher and records supervisor_approved.
    approved_ctx = _StubToolContext(confirmed=True)
    approved = tools.issue_store_credit(
        "ORD-10042891", 314.99, "defective_item", approved_ctx  # type: ignore[arg-type]
    )
    assert approved["status"] == "success"
    assert approved["supervisor_approved"] is True
    assert approved["amount_usd"] == 314.99
