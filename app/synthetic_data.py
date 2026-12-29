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

"""100% synthetic retail catalog, orders, and SQLite-backed resolution ledger.

All customers, orders, products, emails, phone numbers, and street addresses in
this module are strictly fictional demo fixtures for TrailPeak Outfitters.
"""

from __future__ import annotations

import datetime
import json
import os
import sqlite3
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.schemas import OrderStatus


@dataclass(frozen=True)
class SyntheticOrder:
    """Fictional TrailPeak Outfitters order fixture."""

    order_id: str
    customer_id: str
    customer_name: str
    customer_tier: str  # "TrailBase" | "SummitPlus"
    customer_email: str
    customer_phone: str
    shipping_address: str
    sku: str
    item_name: str
    category: str
    purchase_price_usd: float
    shipping_paid_usd: float
    days_since_delivery: int
    warranty_months: int
    status: OrderStatus
    payment_last4: str
    in_stock_for_replacement: bool


SYNTHETIC_ORDERS: dict[str, SyntheticOrder] = {
    "ORD-10042891": SyntheticOrder(
        order_id="ORD-10042891",
        customer_id="CUST-5001",
        customer_name="Alex Rivera",
        customer_tier="SummitPlus",
        customer_email="alex.rivera@example.com",
        customer_phone="555-014-2891",
        shipping_address="124 Pine Ridge Lane, Boulder, CO 80302",
        sku="TP-TENT-301",
        item_name="Alpine Ridge 3-Season Backpacking Tent",
        category="Tents & Shelters",
        purchase_price_usd=289.99,
        shipping_paid_usd=0.00,
        days_since_delivery=12,
        warranty_months=24,
        status=OrderStatus.DELIVERED,
        payment_last4="4242",
        in_stock_for_replacement=True,
    ),
    "ORD-10042892": SyntheticOrder(
        order_id="ORD-10042892",
        customer_id="CUST-5002",
        customer_name="Jordan Patel",
        customer_tier="TrailBase",
        customer_email="jordan.patel@example.com",
        customer_phone="555-019-2892",
        shipping_address="408 Cedar Creek Road, Portland, OR 97205",
        sku="TP-SOCK-104",
        item_name="TrailLite Merino Hiking Socks (3-Pack)",
        category="Apparel & Footwear",
        purchase_price_usd=42.50,
        shipping_paid_usd=5.99,
        days_since_delivery=8,
        warranty_months=12,
        status=OrderStatus.DELIVERED,
        payment_last4="1881",
        in_stock_for_replacement=True,
    ),
    "ORD-10042893": SyntheticOrder(
        order_id="ORD-10042893",
        customer_id="CUST-5003",
        customer_name="Samira Chen",
        customer_tier="SummitPlus",
        customer_email="samira.chen@example.com",
        customer_phone="555-017-2893",
        shipping_address="880 Aspen Way, Salt Lake City, UT 84101",
        sku="TP-POLE-208",
        item_name="SummitPro Carbon Trekking Poles",
        category="Hiking Gear",
        purchase_price_usd=139.00,
        shipping_paid_usd=0.00,
        days_since_delivery=185,
        warranty_months=24,
        status=OrderStatus.DELIVERED,
        payment_last4="9012",
        in_stock_for_replacement=True,
    ),
    "ORD-10042894": SyntheticOrder(
        order_id="ORD-10042894",
        customer_id="CUST-5004",
        customer_name="Devon Brooks",
        customer_tier="TrailBase",
        customer_email="devon.brooks@example.com",
        customer_phone="555-012-2894",
        shipping_address="52 Maple Terrace Drive, Denver, CO 80203",
        sku="TP-JKT-410",
        item_name="Glacier 800-Fill Down Parka",
        category="Outerwear",
        purchase_price_usd=349.00,
        shipping_paid_usd=9.99,
        days_since_delivery=0,
        warranty_months=24,
        status=OrderStatus.CANCELED,
        payment_last4="3301",
        in_stock_for_replacement=True,
    ),
    "ORD-10042895": SyntheticOrder(
        order_id="ORD-10042895",
        customer_id="CUST-5005",
        customer_name="Morgan Nguyen",
        customer_tier="TrailBase",
        customer_email="morgan.nguyen@example.com",
        customer_phone="555-016-2895",
        shipping_address="715 Cascade Boulevard, Seattle, WA 98109",
        sku="TP-PACK-118",
        item_name="RidgeRunner Hydration Pack 18L",
        category="Packs & Hydration",
        purchase_price_usd=78.00,
        shipping_paid_usd=7.50,
        days_since_delivery=48,
        warranty_months=12,
        status=OrderStatus.DELIVERED,
        payment_last4="7744",
        in_stock_for_replacement=True,
    ),
    "ORD-10042896": SyntheticOrder(
        order_id="ORD-10042896",
        customer_id="CUST-5006",
        customer_name="Casey Morales",
        customer_tier="SummitPlus",
        customer_email="casey.morales@example.com",
        customer_phone="555-011-2896",
        shipping_address="290 Birch Street, Bend, OR 97701",
        sku="TP-LAMP-600",
        item_name="Beacon 600LM Rechargeable Headlamp",
        category="Lighting & Electronics",
        purchase_price_usd=64.99,
        shipping_paid_usd=0.00,
        days_since_delivery=0,
        warranty_months=12,
        status=OrderStatus.IN_TRANSIT,
        payment_last4="5510",
        in_stock_for_replacement=False,
    ),
}


class ResolutionLedger:
    """SQLite-backed synthetic ledger preventing duplicate refunds or shipments."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        default_dir = Path(
            os.environ.get("TRAILPEAK_DATA_DIR", "/tmp/trailpeak_data")
        )
        default_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = str(db_path or (default_dir / "resolution_ledger.db"))
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock, sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS resolution_transactions (
                    transaction_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    amount_usd REAL NOT NULL,
                    reason_code TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get_order_transactions(self, order_id: str) -> list[dict[str, Any]]:
        """Returns all previously executed synthetic resolutions for an order."""
        with self._lock, sqlite3.connect(self._db_path) as conn:
            rows = conn.execute(
                """
                SELECT transaction_id, order_id, action_type, amount_usd,
                       reason_code, metadata_json, created_at
                FROM resolution_transactions
                WHERE order_id = ?
                ORDER BY created_at ASC
                """,
                (order_id,),
            ).fetchall()
        return [
            {
                "transaction_id": r[0],
                "order_id": r[1],
                "action_type": r[2],
                "amount_usd": r[3],
                "reason_code": r[4],
                "metadata": json.loads(r[5]),
                "created_at": r[6],
            }
            for r in rows
        ]

    def record_transaction(
        self,
        *,
        transaction_id: str,
        order_id: str,
        action_type: str,
        amount_usd: float,
        reason_code: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persists a synthetic refund, store credit, or replacement transaction."""
        now = datetime.datetime.now(datetime.UTC).isoformat()
        payload = metadata or {}
        with self._lock, sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                INSERT INTO resolution_transactions (
                    transaction_id, order_id, action_type, amount_usd,
                    reason_code, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    transaction_id,
                    order_id,
                    action_type,
                    round(amount_usd, 2),
                    reason_code,
                    json.dumps(payload),
                    now,
                ),
            )
            conn.commit()
        return {
            "transaction_id": transaction_id,
            "order_id": order_id,
            "action_type": action_type,
            "amount_usd": round(amount_usd, 2),
            "reason_code": reason_code,
            "metadata": payload,
            "created_at": now,
        }


_LEDGER_INSTANCE: ResolutionLedger | None = None


def get_resolution_ledger() -> ResolutionLedger:
    """Returns the shared ResolutionLedger instance."""
    global _LEDGER_INSTANCE
    if _LEDGER_INSTANCE is None:
        _LEDGER_INSTANCE = ResolutionLedger()
    return _LEDGER_INSTANCE


def get_synthetic_order(order_id: str) -> dict[str, Any] | None:
    """Returns a copy of a synthetic order dictionary if found."""
    order = SYNTHETIC_ORDERS.get(order_id.strip().upper())
    if order is None:
        return None
    record = asdict(order)
    record["status"] = order.status.value
    return record
