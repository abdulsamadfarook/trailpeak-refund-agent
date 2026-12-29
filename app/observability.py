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

"""Structured JSON logging, PII log filtering, and OpenTelemetry Cloud Trace setup."""

from __future__ import annotations

import datetime
import json
import logging
import os
import sys
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from app.pii_redactor import get_pii_redactor

_TRACING_CONFIGURED = False
_LOGGING_CONFIGURED = False

_RESERVED_LOG_FIELDS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


class PiiRedactingFilter(logging.Filter):
    """Logging filter that scrubs PII from log messages and structured fields."""

    def filter(self, record: logging.LogRecord) -> bool:
        redactor = get_pii_redactor()
        if isinstance(record.msg, str):
            record.msg = redactor.redact_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = redactor.redact_payload(record.args)
            elif isinstance(record.args, tuple):
                record.args = tuple(redactor.redact_payload(a) for a in record.args)

        for key, value in list(record.__dict__.items()):
            if key not in _RESERVED_LOG_FIELDS:
                record.__dict__[key] = redactor.redact_payload(value, field_name=key)
        return True


class JsonFormatter(logging.Formatter):
    """Formats Python log records as Cloud Logging-compatible structured JSON."""

    def __init__(self, service_name: str = "trailpeak-refund-agent") -> None:
        super().__init__()
        self._service_name = service_name

    def format(self, record: logging.LogRecord) -> str:
        redactor = get_pii_redactor()
        message = redactor.redact_text(record.getMessage())
        payload: dict[str, Any] = {
            "timestamp": datetime.datetime.fromtimestamp(
                record.created, tz=datetime.UTC
            ).isoformat(),
            "severity": record.levelname,
            "service": self._service_name,
            "logger": record.name,
            "message": message,
        }
        span = trace.get_current_span()
        span_ctx = span.get_span_context() if span else None
        if span_ctx and span_ctx.is_valid:
            payload["trace_id"] = format(span_ctx.trace_id, "032x")
            payload["span_id"] = format(span_ctx.span_id, "016x")

        for key, value in record.__dict__.items():
            if key not in _RESERVED_LOG_FIELDS and not key.startswith("_"):
                payload[key] = redactor.redact_payload(value, field_name=key)

        if record.exc_info:
            payload["exception"] = redactor.redact_text(
                self.formatException(record.exc_info)
            )

        return json.dumps(payload, default=str)


def configure_logging(
    *,
    service_name: str = "trailpeak-refund-agent",
    level: str | None = None,
) -> logging.Logger:
    """Configures structured JSON logging with active PII redaction."""
    global _LOGGING_CONFIGURED
    app_logger = logging.getLogger("trailpeak")
    if _LOGGING_CONFIGURED:
        return app_logger

    resolved_level = getattr(
        logging, (level or os.environ.get("LOG_LEVEL", "INFO")).upper(), logging.INFO
    )
    app_logger.setLevel(resolved_level)
    app_logger.propagate = False

    pii_filter = PiiRedactingFilter()

    if os.environ.get("K_SERVICE") or os.environ.get(
        "ENABLE_CLOUD_LOGGING", "false"
    ).lower() in {"1", "true", "yes"}:
        try:
            from google.cloud.logging_v2.handlers import StructuredLogHandler

            handler: logging.Handler = StructuredLogHandler(stream=sys.stdout)
        except Exception:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(JsonFormatter(service_name=service_name))
    else:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter(service_name=service_name))

    handler.addFilter(pii_filter)
    app_logger.handlers.clear()
    app_logger.addHandler(handler)
    _LOGGING_CONFIGURED = True
    return app_logger


def configure_tracing(service_name: str = "trailpeak-refund-agent") -> trace.Tracer:
    """Configures OpenTelemetry tracing with CloudTraceSpanExporter when enabled.

    Leaves an existing SDK TracerProvider untouched (for example when ADK's
    ``otel_to_cloud=True`` already installed a provider).
    """
    global _TRACING_CONFIGURED
    if not _TRACING_CONFIGURED:
        current = trace.get_tracer_provider()
        if not isinstance(current, TracerProvider):
            resource = Resource.create({"service.name": service_name})
            provider = TracerProvider(resource=resource)
            project_id = os.environ.get("GOOGLE_CLOUD_PROJECT")
            enable_cloud_trace = os.environ.get(
                "ENABLE_CLOUD_TRACE", "false"
            ).lower() in {"1", "true", "yes"}
            if project_id and enable_cloud_trace:
                try:
                    from opentelemetry.exporter.cloud_trace import (
                        CloudTraceSpanExporter,
                    )

                    exporter = CloudTraceSpanExporter(project_id=project_id)
                    provider.add_span_processor(BatchSpanProcessor(exporter))
                except Exception as exc:
                    get_logger().warning(
                        "CloudTraceSpanExporter unavailable; continuing with local OTel spans",
                        extra={"error_type": type(exc).__name__},
                    )
            trace.set_tracer_provider(provider)
        _TRACING_CONFIGURED = True
    return trace.get_tracer(service_name)


def get_logger(name: str = "trailpeak") -> logging.Logger:
    """Returns a structured TrailPeak logger under the configured hierarchy."""
    configure_logging()
    return logging.getLogger(name)


def get_tracer() -> trace.Tracer:
    """Returns the TrailPeak OpenTelemetry tracer."""
    return configure_tracing()


def log_tool_intent(
    *,
    correlation_id: str,
    tool_name: str,
    agent_name: str,
    session_id: str,
    user_id: str,
    planned_args: dict[str, Any],
) -> None:
    """Logs a tool's intended action before execution with PII redaction."""
    redactor = get_pii_redactor()
    logger = get_logger("trailpeak.audit")
    logger.info("Tool intent recorded prior to execution", extra={
        "event": "tool_intent",
        "correlation_id": correlation_id,
        "tool_name": tool_name,
        "agent_name": agent_name,
        "session_id": session_id,
        "user_id": user_id,
        "planned_args": redactor.redact_payload(planned_args),
    })


def log_tool_outcome(
    *,
    correlation_id: str,
    tool_name: str,
    agent_name: str,
    session_id: str,
    user_id: str,
    status: str,
    latency_ms: float,
    outcome_summary: Any,
) -> None:
    """Logs a tool's actual outcome after execution correlated to its intent."""
    redactor = get_pii_redactor()
    logger = get_logger("trailpeak.audit")
    logger.info("Tool outcome recorded after execution", extra={
        "event": "tool_outcome",
        "correlation_id": correlation_id,
        "tool_name": tool_name,
        "agent_name": agent_name,
        "session_id": session_id,
        "user_id": user_id,
        "status": status,
        "latency_ms": round(latency_ms, 2),
        "outcome_summary": redactor.redact_payload(outcome_summary),
    })
