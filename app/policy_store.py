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

"""Persistent SQLite-backed TF-IDF vector store for TrailPeak policy documents.

Provides fast local vector retrieval across sessions while also allowing
seamless upgrade to Google Cloud Vertex AI Search via ``VertexAiSearchTool``
when ``VERTEX_AI_SEARCH_DATA_STORE_ID`` is configured in the environment.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class PolicyDocument:
    """A single synthetic TrailPeak Outfitters policy passage."""

    policy_id: str
    title: str
    category: str
    content: str


DEFAULT_POLICY_DOCUMENTS: list[PolicyDocument] = [
    PolicyDocument(
        policy_id="POL-RET-001",
        title="Standard 30-Day Return Window",
        category="returns",
        content=(
            "TrailPeak Outfitters accepts returns of delivered merchandise within "
            "30 calendar days of delivery. SummitPlus loyalty members receive an "
            "extended 45-day return window for non-defective returns. Orders that "
            "are still in_transit or already canceled cannot be returned for refund."
        ),
    ),
    PolicyDocument(
        policy_id="POL-FEE-002",
        title="Restocking Fees and Shipping Refunds",
        category="refunds",
        content=(
            "No restocking fee applies to unopened items, defective items, items "
            "damaged in transit, or not-as-described claims. Lightly used items "
            "returned for changed_mind or wrong_size_or_fit incur a 10% restocking "
            "fee for TrailBase members (waived for SummitPlus members). Original "
            "shipping fees are refunded only for defective_item, damaged_in_transit, "
            "or not_as_described claims. Heavily worn non-defective items are "
            "ineligible for card refunds."
        ),
    ),
    PolicyDocument(
        policy_id="POL-HITL-003",
        title="Supervisor Approval Thresholds (Human-in-the-Loop)",
        category="governance",
        content=(
            "Automated card refunds strictly below $100.00 USD may be processed "
            "immediately once order and policy checks succeed. Any card refund of "
            "$100.00 USD or greater requires explicit human supervisor approval "
            "before funds are released. Store credit vouchers of $200.00 USD or "
            "greater and expedited replacement shipments for items valued at "
            "$150.00 USD or more also require supervisor confirmation. "
            "No refund may ever exceed the original order purchase price plus "
            "eligible shipping."
        ),
    ),
    PolicyDocument(
        policy_id="POL-WAR-004",
        title="TrailPeak 1-Year and 2-Year Limited Hardware Warranty",
        category="warranty",
        content=(
            "Manufacturing defects such as torn tent seams, delaminated rainflies, "
            "broken carbon trekking pole locking clamps, zipper failures, and "
            "defective headlamp electronics are covered during the item's warranty "
            "period (12 months for apparel/packs/electronics; 24 months for tents, "
            "poles, and outerwear). After the 30-day return window closes, approved "
            "warranty claims receive either a free replacement shipment (if in stock) "
            "or 100% store credit—cash card refunds are not issued past day 30 "
            "(day 45 for SummitPlus)."
        ),
    ),
    PolicyDocument(
        policy_id="POL-CRD-005",
        title="Store Credit Bonus & Out-of-Window Goodwill Options",
        category="store_credit",
        content=(
            "Customers choosing TrailPeak store credit instead of a card refund "
            "within the return window receive a 10% loyalty bonus (capped at $25 USD). "
            "For non-defective returns slightly past the 30-day window (days 31-60) "
            "in unopened or lightly used condition, TrailPeak cannot issue a card "
            "refund, but agents may offer a 75% courtesy store credit once per order."
        ),
    ),
    PolicyDocument(
        policy_id="POL-SEC-006",
        title="Customer Privacy and PII Handling",
        category="privacy",
        content=(
            "Support agents must never repeat full street addresses, phone numbers, "
            "email addresses, or payment card numbers in logs, summaries, or memory "
            "records. Reference orders strictly by order_id (ORD-########) and the "
            "last 4 card digits when confirming refund destination."
        ),
    ),
]


class TrailPeakPolicyStore:
    """Persistent SQLite policy store with TF-IDF cosine vector retrieval."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        default_dir = Path(
            os.environ.get("TRAILPEAK_DATA_DIR", "/tmp/trailpeak_data")
        )
        default_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = str(db_path or (default_dir / "policy_vector_store.db"))
        self._lock = threading.Lock()
        self._vectorizer: TfidfVectorizer | None = None
        self._doc_matrix: Any = None
        self._cached_docs: list[dict[str, str]] = []
        self._init_and_seed()

    def _init_and_seed(self) -> None:
        with self._lock, sqlite3.connect(self._db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_documents (
                    policy_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    category TEXT NOT NULL,
                    content TEXT NOT NULL
                )
                """
            )
            count = conn.execute("SELECT COUNT(*) FROM policy_documents").fetchone()[0]
            if count == 0:
                conn.executemany(
                    """
                    INSERT INTO policy_documents (policy_id, title, category, content)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        (d.policy_id, d.title, d.category, d.content)
                        for d in DEFAULT_POLICY_DOCUMENTS
                    ],
                )
            conn.commit()
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        with self._lock, sqlite3.connect(self._db_path) as conn:
            rows = conn.execute(
                "SELECT policy_id, title, category, content FROM policy_documents ORDER BY policy_id"
            ).fetchall()
        self._cached_docs = [
            {
                "policy_id": r[0],
                "title": r[1],
                "category": r[2],
                "content": r[3],
            }
            for r in rows
        ]
        corpus = [
            f"{d['title']} {d['category']} {d['content']}" for d in self._cached_docs
        ]
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._doc_matrix = self._vectorizer.fit_transform(corpus)

    def search(
        self, query: str, *, top_k: int = 3, min_score: float = 0.05
    ) -> list[dict[str, Any]]:
        """Retrieves the top matching policy passages using TF-IDF cosine similarity."""
        if not query.strip() or self._vectorizer is None or self._doc_matrix is None:
            return []
        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._doc_matrix).flatten()
        ranked_indices = np.argsort(scores)[::-1]
        results: list[dict[str, Any]] = []
        for idx in ranked_indices[:top_k]:
            score = float(scores[idx])
            if score < min_score:
                continue
            doc = dict(self._cached_docs[int(idx)])
            doc["relevance_score"] = round(score, 4)
            results.append(doc)
        return results


_POLICY_STORE: TrailPeakPolicyStore | None = None


def get_policy_store() -> TrailPeakPolicyStore:
    """Returns the process-wide persistent TrailPeakPolicyStore."""
    global _POLICY_STORE
    if _POLICY_STORE is None:
        _POLICY_STORE = TrailPeakPolicyStore()
    return _POLICY_STORE
