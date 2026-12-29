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

"""Process-wide persistent ADK session, memory, and artifact services.

Registered under ``shared://`` so ADK Web routes, A2A JSON-RPC routes, and the
FastAPI server all share the same persistent databases across turns and restarts.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path
from urllib.parse import quote

from google.adk.artifacts import GcsArtifactService, InMemoryArtifactService
from google.adk.cli.service_registry import get_service_registry
from google.adk.memory import SqliteMemoryService, VertexAiMemoryBankService
from google.adk.sessions import DatabaseSessionService, VertexAiSessionService

from app.secrets import get_secret_provider

SESSION_SERVICE_URI = "shared://session"
ARTIFACT_SERVICE_URI = "shared://artifact"
MEMORY_SERVICE_URI = "shared://memory"


def _local_data_dir() -> Path:
    data_dir = Path(os.environ.get("TRAILPEAK_DATA_DIR", "/tmp/trailpeak_data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def resolve_session_db_url() -> str:
    """Resolves the persistent SQLAlchemy async database URL for session storage.

    Resolution order:
    1. Cloud SQL PostgreSQL via ``INSTANCE_CONNECTION_NAME`` and Secret Manager /
       ``DB_PASS`` (used on Cloud Run via Terraform).
    2. Explicit ``SESSION_DB_URL`` environment variable (e.g. Postgres/AlloyDB).
    3. Local persistent SQLite database (``sqlite+aiosqlite:///...``) so even
       local runs persist conversational state across restarts.
    """
    db_user = os.environ.get("DB_USER", "postgres")
    db_name = os.environ.get("DB_NAME", "postgres")
    db_pass = get_secret_provider().get_secret(
        "trailpeak-refund-agent-db-password",
        env_var="DB_PASS",
    )
    instance_connection_name = os.environ.get("INSTANCE_CONNECTION_NAME")

    if instance_connection_name and db_pass:
        encoded_user = quote(db_user, safe="")
        encoded_pass = quote(db_pass, safe="")
        encoded_instance = instance_connection_name.replace(":", "%3A")
        return (
            f"postgresql+asyncpg://{encoded_user}:{encoded_pass}@"
            f"/{db_name}?host=/cloudsql/{encoded_instance}"
        )

    if explicit_url := os.environ.get("SESSION_DB_URL"):
        return explicit_url

    sqlite_path = _local_data_dir() / "sessions.db"
    return f"sqlite+aiosqlite:///{sqlite_path}"


@functools.cache
def get_session_service():
    """Returns a persistent process-wide ADK session service."""
    agent_engine_id = os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_ID")
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
    if agent_engine_id and project_id:
        return VertexAiSessionService(
            project=project_id,
            location=location,
            agent_engine_id=agent_engine_id,
        )
    return DatabaseSessionService(db_url=resolve_session_db_url())


@functools.cache
def get_memory_service():
    """Returns a persistent process-wide ADK memory service.

    Uses Vertex AI Memory Bank when running on Vertex AI Agent Engine, and
    ADK's persistent SQLite FTS memory service locally / on Cloud Run.
    """
    agent_engine_id = os.environ.get("GOOGLE_CLOUD_AGENT_ENGINE_ID")
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
    if agent_engine_id and project_id:
        return VertexAiMemoryBankService(
            project=project_id,
            location=location,
            agent_engine_id=agent_engine_id,
        )
    memory_db_path = _local_data_dir() / "memory.db"
    return SqliteMemoryService(db_path=str(memory_db_path))


@functools.cache
def get_artifact_service():
    """Process-wide artifact service: GCS when a bucket is set, else in-memory."""
    if bucket := os.environ.get("LOGS_BUCKET_NAME"):
        return GcsArtifactService(bucket_name=bucket)
    return InMemoryArtifactService()


_registry = get_service_registry()
_registry.register_session_service("shared", lambda uri, **kw: get_session_service())
_registry.register_memory_service("shared", lambda uri, **kw: get_memory_service())
_registry.register_artifact_service("shared", lambda uri, **kw: get_artifact_service())
