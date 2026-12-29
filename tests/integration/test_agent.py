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

"""In-process streaming integration test for the TrailPeak ADK App."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.memory import SqliteMemoryService
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService
from google.genai import types

from app.agent import app as adk_app


@pytest.mark.asyncio
async def test_agent_stream_with_persistent_session(tmp_path: Path) -> None:
    """Verifies streaming responses end-to-end with persistent SQLite services."""
    if not (
        os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GEMINI_API_KEY")
    ):
        pytest.skip(
            "Set GOOGLE_CLOUD_PROJECT or GEMINI_API_KEY to run live integration tests."
        )

    session_service = DatabaseSessionService(
        db_url=f"sqlite+aiosqlite:///{tmp_path / 'integration_sessions.db'}"
    )
    memory_service = SqliteMemoryService(db_path=str(tmp_path / "integration_memory.db"))

    session = await session_service.create_session(
        user_id="integration_user", app_name=adk_app.name
    )
    runner = Runner(
        app=adk_app,
        session_service=session_service,
        memory_service=memory_service,
    )

    message = types.Content(
        role="user",
        parts=[
            types.Part.from_text(
                text="Can you check my return options for order ORD-10042892?"
            )
        ],
    )

    events = []
    async for event in runner.run_async(
        new_message=message,
        user_id="integration_user",
        session_id=session.id,
        run_config=RunConfig(streaming_mode=StreamingMode.SSE),
    ):
        events.append(event)

    assert len(events) > 0, "Expected at least one streamed event"
    assert any(
        event.content
        and event.content.parts
        and any(part.text for part in event.content.parts)
        for event in events
    ), "Expected at least one event with text content"
