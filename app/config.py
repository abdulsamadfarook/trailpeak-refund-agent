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

"""Centralized configuration and strategic model routing for TrailPeak."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum

from google.adk.models import Gemini
from google.genai import types


class ModelTier(StrEnum):
    """Task-complexity tiers for strategic Gemini model routing."""

    LITE = "lite"  # Compaction summarization, fast policy retrieval, JSON formatting
    FAST = "fast"  # Coordinator routing, order investigation, fulfillment execution
    REASONING = "reasoning"  # Complex dispute synthesis & policy compliance auditing


@dataclass(frozen=True)
class TrailPeakConfig:
    """Environment-driven application and AgentOps settings."""

    service_name: str
    lite_model: str
    fast_model: str
    reasoning_model: str
    http_timeout_ms: int
    compaction_token_threshold: int
    compaction_event_retention_size: int
    hitl_refund_threshold_usd: float
    hitl_store_credit_threshold_usd: float
    hitl_expedited_replacement_threshold_usd: float
    vertex_ai_search_data_store_id: str | None
    model_armor_template: str | None
    data_dir: str


def get_config() -> TrailPeakConfig:
    """Reads current environment-driven TrailPeakConfig (respecting late load_dotenv)."""
    return TrailPeakConfig(
        service_name="trailpeak-refund-agent",
        lite_model=os.environ.get("TRAILPEAK_LITE_MODEL", "gemini-3.5-flash-lite"),
        fast_model=os.environ.get("TRAILPEAK_FAST_MODEL", "gemini-3.8-flash"),
        reasoning_model=os.environ.get(
            "TRAILPEAK_REASONING_MODEL", "gemini-3.1-pro-preview"
        ),
        http_timeout_ms=int(os.environ.get("TRAILPEAK_HTTP_TIMEOUT_MS", "60000")),
        compaction_token_threshold=int(
            os.environ.get("TRAILPEAK_COMPACTION_TOKEN_THRESHOLD", "24000")
        ),
        compaction_event_retention_size=int(
            os.environ.get("TRAILPEAK_COMPACTION_EVENT_RETENTION", "6")
        ),
        hitl_refund_threshold_usd=float(
            os.environ.get("TRAILPEAK_HITL_REFUND_THRESHOLD_USD", "100.0")
        ),
        hitl_store_credit_threshold_usd=float(
            os.environ.get("TRAILPEAK_HITL_STORE_CREDIT_THRESHOLD_USD", "200.0")
        ),
        hitl_expedited_replacement_threshold_usd=float(
            os.environ.get("TRAILPEAK_HITL_REPLACEMENT_THRESHOLD_USD", "150.0")
        ),
        vertex_ai_search_data_store_id=os.environ.get("VERTEX_AI_SEARCH_DATA_STORE_ID"),
        model_armor_template=os.environ.get("MODEL_ARMOR_TEMPLATE"),
        data_dir=os.environ.get("TRAILPEAK_DATA_DIR", "/tmp/trailpeak_data"),
    )


def get_model_name_for_tier(tier: ModelTier) -> str:
    """Maps a task complexity tier to its configured Gemini model identifier.

    - ``ModelTier.LITE`` -> ``gemini-3.5-flash-lite`` for low-latency policy
      retrieval, typed formatting, and history compaction summarization.
    - ``ModelTier.FAST`` -> ``gemini-3.8-flash`` for interactive coordination,
      order investigation, and tool execution.
    - ``ModelTier.REASONING`` -> ``gemini-3.1-pro-preview`` for complex
      multi-policy resolution drafting and self-evaluation compliance auditing.
    """
    cfg = get_config()
    mapping = {
        ModelTier.LITE: cfg.lite_model,
        ModelTier.FAST: cfg.fast_model,
        ModelTier.REASONING: cfg.reasoning_model,
    }
    return mapping[tier]


def route_model_for_task(tier: ModelTier) -> Gemini:
    """Builds a retry-hardened ADK Gemini model instance for a task tier."""
    return Gemini(
        model=get_model_name_for_tier(tier),
        retry_options=types.HttpRetryOptions(attempts=3),
    )


def build_safety_generate_config(
    *, temperature: float = 0.2
) -> types.GenerateContentConfig:
    """Builds GenerateContentConfig with Gemini safety settings and HTTP timeout."""
    cfg = get_config()
    return types.GenerateContentConfig(
        temperature=temperature,
        http_options=types.HttpOptions(timeout=cfg.http_timeout_ms),
        safety_settings=[
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            ),
            types.SafetySetting(
                category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                threshold=types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
            ),
        ],
    )
