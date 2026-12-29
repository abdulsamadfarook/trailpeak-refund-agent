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

"""Unit tests for persistent storage, async memory consolidation, and secrets."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.adk.events import Event
from google.adk.memory import SqliteMemoryService
from google.adk.sessions import DatabaseSessionService
from google.genai import types

from app.app_utils import services
from app.memory import consolidate_session_memory_async, drain_background_memory_tasks
from app.policy_store import TrailPeakPolicyStore
from app.secrets import SecretManagerProvider


def test_persistent_policy_vector_store_retrieves_grounded_policies(tmp_path) -> None:
    db_file = tmp_path / "policies.db"
    store = TrailPeakPolicyStore(db_path=db_file)
    assert db_file.exists()

    hitl_hits = store.search("supervisor approval threshold 100 dollar card refund")
    assert len(hitl_hits) >= 1
    assert hitl_hits[0]["policy_id"] == "POL-HITL-003"

    warranty_hits = store.search("broken carbon trekking poles hardware warranty 24 months")
    assert any(h["policy_id"] == "POL-WAR-004" for h in warranty_hits)


@pytest.mark.asyncio
async def test_persistent_sqlite_session_service_persists_state(tmp_path) -> None:
    db_path = tmp_path / "sessions.db"
    svc = DatabaseSessionService(db_url=f"sqlite+aiosqlite:///{db_path}")

    created = await svc.create_session(
        app_name="app",
        user_id="user-persist",
        state={"active_order_id": "ORD-10042891", "customer_tier": "SummitPlus"},
    )
    fetched = await svc.get_session(
        app_name="app", user_id="user-persist", session_id=created.id
    )

    assert fetched is not None
    assert fetched.state["active_order_id"] == "ORD-10042891"
    assert db_path.exists()


@pytest.mark.asyncio
async def test_async_memory_consolidation_scrubs_pii_and_persists(tmp_path) -> None:
    memory_db = tmp_path / "memory.db"
    memory_svc = SqliteMemoryService(db_path=str(memory_db))
    session_svc = DatabaseSessionService(
        db_url=f"sqlite+aiosqlite:///{tmp_path / 'sess.db'}"
    )

    session = await session_svc.create_session(app_name="app", user_id="user-mem")
    event = Event(
        author="user",
        content=types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text=(
                        "Remember I prefer store credit on SummitPlus orders. "
                        "My email is alex.rivera@example.com and phone is 555-014-2891."
                    )
                )
            ],
        ),
    )
    await session_svc.append_event(session=session, event=event)
    persisted_session = await session_svc.get_session(
        app_name="app", user_id="user-mem", session_id=session.id
    )

    cb_ctx = SimpleNamespace(
        _invocation_context=SimpleNamespace(
            memory_service=memory_svc,
            session=persisted_session,
        )
    )

    # Runs non-blocking via asyncio.create_task and returns None immediately.
    result = await consolidate_session_memory_async(cb_ctx)  # type: ignore[arg-type]
    assert result is None

    await drain_background_memory_tasks(timeout_seconds=5.0)
    search_resp = await memory_svc.search_memory(
        app_name="app", user_id="user-mem", query="store credit SummitPlus"
    )
    assert len(search_resp.memories) >= 1
    stored_text = " ".join(
        part.text
        for mem in search_resp.memories
        if mem.content and mem.content.parts
        for part in mem.content.parts
        if part.text
    )
    assert "store credit" in stored_text.lower()
    assert "alex.rivera@example.com" not in stored_text
    assert "555-014-2891" not in stored_text


def test_secret_manager_provider_env_fallback(monkeypatch) -> None:
    monkeypatch.setenv("TEST_WEBHOOK_SECRET", "synthetic-test-value")
    provider = SecretManagerProvider(project_id="demo-project")
    val = provider.get_secret("demo-secret", env_var="TEST_WEBHOOK_SECRET")
    assert val == "synthetic-test-value"


def test_resolve_session_db_url_defaults_to_persistent_sqlite(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("INSTANCE_CONNECTION_NAME", raising=False)
    monkeypatch.delenv("DB_PASS", raising=False)
    monkeypatch.delenv("SESSION_DB_URL", raising=False)
    monkeypatch.setenv("TRAILPEAK_DATA_DIR", str(tmp_path))

    url = services.resolve_session_db_url()
    assert url.startswith("sqlite+aiosqlite:///")
    assert str(tmp_path) in url
