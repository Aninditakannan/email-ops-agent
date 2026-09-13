from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.human_in_the_loop.review import ReviewDecision, ReviewItem, ReviewQueue
from src.models.email import InboundEmail
from src.observability.cost_tracker import trace_cost_breakdown
from src.observability.tracing import PipelineSpan, TraceStore
from src.pipeline.orchestrator import PipelineOrchestrator, PipelineResult

router = APIRouter()

_orchestrator: PipelineOrchestrator | None = None
_trace_store: TraceStore | None = None
_review_queue: ReviewQueue | None = None
_results: dict[str, PipelineResult] = {}


def init_routes(
    orchestrator: PipelineOrchestrator,
    trace_store: TraceStore,
    review_queue: ReviewQueue,
):
    global _orchestrator, _trace_store, _review_queue
    _orchestrator = orchestrator
    _trace_store = trace_store
    _review_queue = review_queue


# --- Email Processing ---


@router.post("/api/v1/email/process")
async def process_email(email: InboundEmail) -> dict[str, Any]:
    if not _orchestrator or not _trace_store or not _review_queue:
        raise HTTPException(status_code=503, detail="Service not initialized")

    result = await _orchestrator.process_email(email)
    _results[result.pipeline_id] = result

    trace = _trace_store.create_trace(result.pipeline_id, email.id)
    for agent_trace in result.traces:
        confidence = 0.0
        if result.classification and agent_trace.agent_name == "classifier":
            confidence = result.classification.confidence
        elif result.entities and agent_trace.agent_name == "extractor":
            confidence = result.entities.confidence
        elif result.action_plan and agent_trace.agent_name == "router":
            confidence = result.action_plan.confidence
        elif result.response and agent_trace.agent_name == "responder":
            confidence = result.response.confidence
        trace.add_span(PipelineSpan.from_agent_trace(agent_trace, confidence))
    trace.finalize(result.status, result.overall_confidence)

    if result.status in ("awaiting_review", "escalated"):
        _review_queue.add(
            ReviewItem(
                pipeline_id=result.pipeline_id,
                email_id=email.id,
                response_subject=result.response.subject if result.response else "",
                response_body=result.response.body if result.response else "",
                overall_confidence=result.overall_confidence,
                escalation_reason=result.escalation_reason,
                classification=result.classification.model_dump() if result.classification else {},
                entities=result.entities.model_dump() if result.entities else {},
            )
        )

    return {
        "pipeline_id": result.pipeline_id,
        "status": result.status,
        "confidence": result.overall_confidence,
        "cost_usd": result.total_cost_usd,
        "latency_ms": round(result.total_latency_ms, 1),
        "trace_id": trace.trace_id,
    }


@router.get("/api/v1/email/result/{pipeline_id}")
async def get_result(pipeline_id: str) -> dict[str, Any]:
    result = _results.get(pipeline_id)
    if not result:
        raise HTTPException(status_code=404, detail="Pipeline result not found")
    return result.to_dict()


# --- Tracing ---


@router.get("/api/v1/traces")
async def list_traces(limit: int = 50) -> list[dict[str, Any]]:
    if not _trace_store:
        return []
    return [t.model_dump() for t in _trace_store.list_traces(limit)]


@router.get("/api/v1/traces/{trace_id}")
async def get_trace(trace_id: str) -> dict[str, Any]:
    if not _trace_store:
        raise HTTPException(status_code=503, detail="Trace store not initialized")
    trace = _trace_store.get_trace(trace_id)
    if not trace:
        raise HTTPException(status_code=404, detail="Trace not found")
    return trace.model_dump()


# --- Cost ---


@router.get("/api/v1/cost/summary")
async def cost_summary() -> dict[str, Any]:
    if not _trace_store:
        return {}
    return _trace_store.get_cost_summary()


@router.get("/api/v1/cost/breakdown/{pipeline_id}")
async def cost_breakdown(pipeline_id: str) -> dict[str, Any]:
    result = _results.get(pipeline_id)
    if not result:
        raise HTTPException(status_code=404, detail="Pipeline result not found")
    return trace_cost_breakdown(result.traces)


# --- Human-in-the-Loop Review ---


@router.get("/api/v1/review/queue")
async def review_queue_list() -> list[dict[str, Any]]:
    if not _review_queue:
        return []
    return [item.model_dump() for item in _review_queue.list_pending()]


@router.get("/api/v1/review/stats")
async def review_stats() -> dict[str, int]:
    if not _review_queue:
        return {}
    return _review_queue.stats()


class ReviewRequest(BaseModel):
    decision: ReviewDecision
    reviewer_notes: str | None = None
    modified_response: str | None = None


@router.post("/api/v1/review/{pipeline_id}")
async def submit_review(pipeline_id: str, request: ReviewRequest) -> dict[str, Any]:
    if not _review_queue:
        raise HTTPException(status_code=503, detail="Review queue not initialized")
    item = _review_queue.decide(
        pipeline_id=pipeline_id,
        decision=request.decision,
        reviewer_notes=request.reviewer_notes,
        modified_response=request.modified_response,
    )
    if not item:
        raise HTTPException(status_code=404, detail="Review item not found")
    return item.model_dump()


# --- Health ---


@router.get("/api/v1/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
