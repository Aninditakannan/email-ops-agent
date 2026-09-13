import pytest
from fastapi.testclient import TestClient

from src.api.routes import init_routes, router
from src.human_in_the_loop.review import ReviewQueue
from src.observability.tracing import TraceStore
from src.pipeline.orchestrator import PipelineOrchestrator
from src.tools.setup import create_default_registry
from tests.mock_llm import MockLLMClient


@pytest.fixture
def client():
    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(router)

    llm = MockLLMClient()
    registry = create_default_registry()
    trace_store = TraceStore()
    review_queue = ReviewQueue()
    orchestrator = PipelineOrchestrator(llm=llm, tool_registry=registry)

    init_routes(orchestrator, trace_store, review_queue)

    return TestClient(app)


def test_health(client):
    resp = client.get("/api/v1/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_process_email(client):
    email_payload = {
        "id": "test-api-001",
        "sender": "sarah.chen@example.com",
        "recipient": "support@company.com",
        "subject": "Refund request",
        "body": "I want a refund for order ORD-4521. The headphones are broken.",
    }
    resp = client.post("/api/v1/email/process", json=email_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "pipeline_id" in data
    assert data["status"] in ("auto_responded", "awaiting_review", "escalated")
    assert "confidence" in data
    assert "cost_usd" in data
    assert "trace_id" in data


def test_get_result(client):
    email_payload = {
        "id": "test-api-002",
        "sender": "sarah.chen@example.com",
        "recipient": "support@company.com",
        "subject": "Refund request",
        "body": "Refund please",
    }
    resp = client.post("/api/v1/email/process", json=email_payload)
    pipeline_id = resp.json()["pipeline_id"]

    resp = client.get(f"/api/v1/email/result/{pipeline_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["classification"]["category"] == "refund_request"
    assert data["response"] is not None


def test_get_result_not_found(client):
    resp = client.get("/api/v1/email/result/nonexistent")
    assert resp.status_code == 404


def test_traces(client):
    email_payload = {
        "id": "test-api-003",
        "sender": "test@example.com",
        "recipient": "support@company.com",
        "subject": "Test",
        "body": "Test email",
    }
    client.post("/api/v1/email/process", json=email_payload)

    resp = client.get("/api/v1/traces")
    assert resp.status_code == 200
    traces = resp.json()
    assert len(traces) >= 1
    assert "spans" in traces[0]


def test_cost_summary(client):
    resp = client.get("/api/v1/cost/summary")
    assert resp.status_code == 200


def test_review_queue_empty(client):
    resp = client.get("/api/v1/review/queue")
    assert resp.status_code == 200


def test_review_stats(client):
    resp = client.get("/api/v1/review/stats")
    assert resp.status_code == 200
