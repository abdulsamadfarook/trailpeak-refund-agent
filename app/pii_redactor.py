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

"""Active PII redaction pipeline backed by Cloud DLP and deterministic scrubbers.

Applied consistently across structured logs, intent-vs-outcome audit trails,
model/tool payloads, and asynchronous memory consolidation so raw sensitive data
is never persisted to storage or telemetry.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

# Deterministic fallback patterns covering common retail PII fields.
_PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "EMAIL_ADDRESS",
        re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "US_SOCIAL_SECURITY_NUMBER",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
        "[REDACTED_SSN]",
    ),
    (
        "CREDIT_CARD_NUMBER",
        re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "PHONE_NUMBER",
        re.compile(
            r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)"
        ),
        "[REDACTED_PHONE]",
    ),
    (
        "STREET_ADDRESS",
        re.compile(
            r"\b\d{1,5}\s+[A-Za-z0-9.\-\s]{2,40}\s+"
            r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|Court|Ct|Way|Trail|Trl)\b"
            r"(?:,\s*[A-Za-z\s]+,\s*[A-Z]{2}\s+\d{5}(?:-\d{4})?)?",
            re.IGNORECASE,
        ),
        "[REDACTED_ADDRESS]",
    ),
    (
        "AUTH_TOKEN",
        re.compile(r"\b(?:Bearer\s+[A-Za-z0-9._\-]{12,}|tp_live_[A-Za-z0-9_]{10,})\b"),
        "[REDACTED_TOKEN]",
    ),
]

_SENSITIVE_FIELD_NAMES = frozenset(
    {
        "customer_email",
        "email",
        "phone",
        "customer_phone",
        "shipping_address",
        "billing_address",
        "address",
        "ssn",
        "card_number",
        "payment_token",
    }
)


class PiiRedactor:
    """Scrubs PII using Google Cloud DLP (SDP) when enabled, plus local regex rules."""

    def __init__(
        self,
        *,
        project_id: str | None = None,
        enable_cloud_dlp: bool | None = None,
    ) -> None:
        self._project_id = project_id or os.environ.get("GOOGLE_CLOUD_PROJECT")
        if enable_cloud_dlp is None:
            self._enable_cloud_dlp = os.environ.get(
                "ENABLE_CLOUD_DLP", "false"
            ).lower() in {"1", "true", "yes"}
        else:
            self._enable_cloud_dlp = enable_cloud_dlp
        self._dlp_client = None

    def _get_dlp_client(self):
        if self._dlp_client is None:
            from google.cloud import dlp_v2

            self._dlp_client = dlp_v2.DlpServiceClient()
        return self._dlp_client

    def _deidentify_with_cloud_dlp(self, text: str) -> str:
        """Calls Google Cloud Sensitive Data Protection (DLP) deidentify_content."""
        if not (self._enable_cloud_dlp and self._project_id and text.strip()):
            return text
        try:
            client = self._get_dlp_client()
            parent = f"projects/{self._project_id}/locations/global"
            inspect_config = {
                "info_types": [
                    {"name": "EMAIL_ADDRESS"},
                    {"name": "PHONE_NUMBER"},
                    {"name": "CREDIT_CARD_NUMBER"},
                    {"name": "US_SOCIAL_SECURITY_NUMBER"},
                    {"name": "STREET_ADDRESS"},
                ]
            }
            deidentify_config = {
                "info_type_transformations": {
                    "transformations": [
                        {
                            "primitive_transformation": {
                                "replace_with_info_type_config": {}
                            }
                        }
                    ]
                }
            }
            response = client.deidentify_content(
                request={
                    "parent": parent,
                    "deidentify_config": deidentify_config,
                    "inspect_config": inspect_config,
                    "item": {"value": text},
                }
            )
            return response.item.value
        except Exception as exc:
            logger.debug(
                "Cloud DLP unavailable; using deterministic local PII scrubber",
                extra={"error_type": type(exc).__name__},
            )
            return text

    def redact_text(self, text: str) -> str:
        """Scrubs sensitive PII tokens from a string.

        Args:
            text: Arbitrary input string (user message, tool output, or log line).

        Returns:
            Text with emails, phone numbers, SSNs, card numbers, addresses, and
            tokens replaced by safe placeholders.
        """
        if not text:
            return text
        scrubbed = self._deidentify_with_cloud_dlp(text)
        for _, pattern, replacement in _PII_PATTERNS:
            scrubbed = pattern.sub(replacement, scrubbed)
        return scrubbed

    def redact_payload(self, value: Any, *, field_name: str | None = None) -> Any:
        """Recursively scrubs PII from nested dicts, lists, and strings.

        Args:
            value: Any JSON-like Python object.
            field_name: Optional enclosing key name for field-level masking.

        Returns:
            A sanitized copy safe for structured logs, traces, and memory storage.
        """
        if field_name and field_name.lower() in _SENSITIVE_FIELD_NAMES:
            return f"[REDACTED_{field_name.upper()}]"
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            return {
                k: self.redact_payload(v, field_name=str(k))
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [self.redact_payload(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.redact_payload(item) for item in value)
        return value


_DEFAULT_REDACTOR = PiiRedactor()


def get_pii_redactor() -> PiiRedactor:
    """Returns the shared PiiRedactor instance."""
    return _DEFAULT_REDACTOR
