import time
import uuid
from typing import Any

from pydantic import BaseModel, Field

from src.models.agent import AgentTrace


class PipelineSpan(BaseModel):
    span_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    agent_name: str
    model: str = ""
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    retries: int = 0
    confidence: float = 0.0
    error: str | None = None
    tool_calls: list[str] = Field(default_factory=list)

    @classmethod
    def from_agent_trace(cls, trace: AgentTrace, confidence: float = 0.0) -> "PipelineSpan":
        return cls(
            agent_name=trace.agent_name,
            model=trace.model,
            latency_ms=trace.latency_ms,
            input_tokens=trace.usage.input_tokens,
            output_tokens=trace.usage.output_tokens,
            cost_usd=trace.cost_usd,
            retries=trace.retries,
            confidence=confidence,
            error=trace.error,
        )


class PipelineTrace(BaseModel):
    trace_id: str = Field(default_factory=lambda: f"trace-{uuid.uuid4().hex[:8]}")
    pipeline_id: str = ""
    email_id: str = ""
    spans: list[PipelineSpan] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    total_cost_usd: float = 0.0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    overall_confidence: float = 0.0
    status: str = ""
    started_at: float = Field(default_factory=time.time)

    def add_span(self, span: PipelineSpan):
        self.spans.append(span)
        self.total_cost_usd = sum(s.cost_usd for s in self.spans)
        self.total_input_tokens = sum(s.input_tokens for s in self.spans)
        self.total_output_tokens = sum(s.output_tokens for s in self.spans)

    def finalize(self, status: str, confidence: float):
        self.status = status
        self.overall_confidence = confidence
        self.total_latency_ms = (time.time() - self.started_at) * 1000


class TraceStore:
    def __init__(self):
        self._traces: dict[str, PipelineTrace] = {}

    def create_trace(self, pipeline_id: str, email_id: str) -> PipelineTrace:
        trace = PipelineTrace(pipeline_id=pipeline_id, email_id=email_id)
        self._traces[trace.trace_id] = trace
        return trace

    def get_trace(self, trace_id: str) -> PipelineTrace | None:
        return self._traces.get(trace_id)

    def list_traces(self, limit: int = 50) -> list[PipelineTrace]:
        traces = sorted(self._traces.values(), key=lambda t: t.started_at, reverse=True)
        return traces[:limit]

    def get_cost_summary(self) -> dict[str, Any]:
        if not self._traces:
            return {"total_runs": 0, "total_cost_usd": 0.0, "avg_cost_usd": 0.0}

        total_cost = sum(t.total_cost_usd for t in self._traces.values())
        return {
            "total_runs": len(self._traces),
            "total_cost_usd": round(total_cost, 6),
            "avg_cost_usd": round(total_cost / len(self._traces), 6),
            "avg_latency_ms": round(
                sum(t.total_latency_ms for t in self._traces.values()) / len(self._traces), 1
            ),
            "avg_confidence": round(
                sum(t.overall_confidence for t in self._traces.values()) / len(self._traces), 3
            ),
        }
