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

"""Asynchronous background memory consolidation with active PII scrubbing."""

from __future__ import annotations

import asyncio
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.genai import types

from app.observability import get_logger
from app.pii_redactor import get_pii_redactor

# Retains strong references to in-flight background memory consolidation tasks
# until completion so asyncio never garbage-collects running tasks.
_BACKGROUND_MEMORY_TASKS: set[asyncio.Task[Any]] = set()


def _scrub_session_events_for_memory(session: Any) -> list[Any]:
    """Returns shallow-sanitized copies of session events with PII redacted."""
    redactor = get_pii_redactor()
    events = getattr(session, "events", None) or []
    sanitized_events: list[Any] = []
    for event in events:
        content = getattr(event, "content", None)
        if content and getattr(content, "parts", None):
            cleaned_parts = []
            changed = False
            for part in content.parts:
                text = getattr(part, "text", None)
                if text:
                    cleaned = redactor.redact_text(text)
                    if cleaned != text:
                        changed = True
                        cleaned_parts.append(types.Part.from_text(text=cleaned))
                    else:
                        cleaned_parts.append(part)
                else:
                    cleaned_parts.append(part)
            if changed and hasattr(event, "model_copy"):
                cleaned_content = types.Content(
                    role=content.role, parts=cleaned_parts
                )
                event = event.model_copy(update={"content": cleaned_content})
        sanitized_events.append(event)
    return sanitized_events


async def _run_memory_consolidation(callback_context: CallbackContext) -> None:
    """Background coroutine that scrubs PII and consolidates session memory."""
    logger = get_logger("trailpeak.memory")
    inv_ctx = getattr(callback_context, "_invocation_context", None)
    memory_service = getattr(inv_ctx, "memory_service", None)
    session = getattr(inv_ctx, "session", None)
    if memory_service is None or session is None:
        return

    try:
        sanitized_events = _scrub_session_events_for_memory(session)
        if hasattr(session, "model_copy"):
            sanitized_session = session.model_copy(update={"events": sanitized_events})
        else:
            sanitized_session = session

        await memory_service.add_session_to_memory(sanitized_session)
        logger.info(
            "Completed asynchronous background memory consolidation",
            extra={
                "event": "async_memory_consolidated",
                "session_id": getattr(session, "id", "unknown"),
                "user_id": getattr(session, "user_id", "unknown"),
                "event_count": len(sanitized_events),
            },
        )
    except Exception as exc:
        logger.warning(
            "Background memory consolidation failed",
            extra={
                "event": "async_memory_failed",
                "error_type": type(exc).__name__,
            },
        )


async def consolidate_session_memory_async(
    callback_context: CallbackContext,
) -> types.Content | None:
    """ADK after_agent_callback scheduling memory consolidation off the request path.

    Spawns ``asyncio.create_task`` so expensive memory extraction/indexing runs
    asynchronously without blocking the customer-facing turn response.
    """
    inv_ctx = getattr(callback_context, "_invocation_context", None)
    if getattr(inv_ctx, "memory_service", None) is None:
        return None

    task = asyncio.create_task(
        _run_memory_consolidation(callback_context),
        name=f"trailpeak-memory-{getattr(getattr(inv_ctx, 'session', None), 'id', 'session')}",
    )
    _BACKGROUND_MEMORY_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_MEMORY_TASKS.discard)
    return None


async def drain_background_memory_tasks(timeout_seconds: float = 5.0) -> None:
    """Awaits all in-flight background memory tasks (useful in shutdown and tests)."""
    if not _BACKGROUND_MEMORY_TASKS:
        return
    await asyncio.wait(list(_BACKGROUND_MEMORY_TASKS), timeout=timeout_seconds)
