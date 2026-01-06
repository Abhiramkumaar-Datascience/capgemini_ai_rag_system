from __future__ import annotations

import os
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

from openinference.instrumentation.llama_index import LlamaIndexInstrumentor

from .settings import settings


def setup_phoenix_tracing() -> None:
    """Send OpenTelemetry traces to Phoenix.

    Phoenix natively supports OpenInference traces. We use OpenTelemetry OTLP exporter.
    """
    if not settings.phoenix_enable:
        return

    # OTLP HTTP endpoint for Phoenix (collector runs on same Phoenix server)
    # Phoenix accepts OTLP HTTP at /v1/traces in many setups; this is configurable.
    # We'll use PHOENIX_COLLECTOR_ENDPOINT if provided.
    endpoint = settings.phoenix_collector_endpoint.rstrip("/") + "/v1/traces"

    provider = TracerProvider()
    exporter = OTLPSpanExporter(endpoint=endpoint)
    processor = BatchSpanProcessor(exporter)
    provider.add_span_processor(processor)

    # Register global tracer provider
    from opentelemetry import trace  # local import to avoid side effects
    trace.set_tracer_provider(provider)

    # Auto-instrument llamaindex
    LlamaIndexInstrumentor().instrument()
