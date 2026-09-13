import pytest

from src.models.email import InboundEmail
from src.pipeline.orchestrator import PipelineOrchestrator
from src.tools.setup import create_default_registry
from tests.mock_llm import MockLLMClient


@pytest.fixture
def mock_llm():
    return MockLLMClient()


@pytest.fixture
def orchestrator(mock_llm):
    registry = create_default_registry()
    return PipelineOrchestrator(
        llm=mock_llm,
        tool_registry=registry,
        confidence_threshold=0.7,
    )


@pytest.fixture
def sample_email():
    return InboundEmail(
        id="test-email-001",
        sender="sarah.chen@example.com",
        recipient="support@company.com",
        subject="Refund request for Wireless Headphones Pro",
        body=(
            "Hi,\n\n"
            "I'd like to request a refund for my recent order ORD-4521. "
            "The Wireless Headphones Pro ($79.99) aren't working properly — "
            "the left ear cup has no audio.\n\n"
            "Please process the refund to my original payment method.\n\n"
            "Thanks,\nSarah Chen"
        ),
    )


async def test_full_pipeline(orchestrator, sample_email):
    result = await orchestrator.process_email(sample_email)

    assert result.email_id == "test-email-001"
    assert result.status == "auto_responded"
    assert result.overall_confidence >= 0.7

    # Classification
    assert result.classification is not None
    assert result.classification.category == "refund_request"
    assert result.classification.urgency == "medium"

    # Extraction
    assert result.entities is not None
    assert result.entities.customer_name == "Sarah Chen"
    assert result.entities.order_id == "ORD-4521"
    assert 79.99 in result.entities.amounts

    # Action plan
    assert result.action_plan is not None
    assert "lookup_customer" in result.action_plan.actions
    assert result.action_plan.should_escalate is False

    # Tool results
    assert "lookup_customer" in result.tool_results
    assert result.tool_results["lookup_customer"]["name"] == "Sarah Chen"
    assert "lookup_order" in result.tool_results
    assert result.tool_results["lookup_order"]["amount"] == 79.99

    # Response
    assert result.response is not None
    assert "ORD-4521" in result.response.body
    assert result.response.confidence > 0

    # Traces
    assert len(result.traces) == 4
    agent_names = [t.agent_name for t in result.traces]
    assert agent_names == ["classifier", "extractor", "router", "responder"]

    # Cost
    assert result.total_cost_usd >= 0
    assert result.total_latency_ms > 0


async def test_low_confidence_escalation(mock_llm, sample_email):
    registry = create_default_registry()
    orchestrator = PipelineOrchestrator(
        llm=mock_llm,
        tool_registry=registry,
        confidence_threshold=0.95,
    )
    result = await orchestrator.process_email(sample_email)

    assert result.status == "awaiting_review"
    assert result.escalation_reason is not None
    assert "confidence" in result.escalation_reason.lower()


async def test_pipeline_result_serialization(orchestrator, sample_email):
    result = await orchestrator.process_email(sample_email)
    data = result.to_dict()

    assert isinstance(data, dict)
    assert "pipeline_id" in data
    assert "classification" in data
    assert "entities" in data
    assert "action_plan" in data
    assert "response" in data
    assert "traces" in data
    assert isinstance(data["traces"], list)
    assert data["total_cost_usd"] >= 0


async def test_pipeline_traces_have_latency(orchestrator, sample_email):
    result = await orchestrator.process_email(sample_email)

    for trace in result.traces:
        assert trace.latency_ms >= 0
        assert trace.model == "mock-model"
        assert trace.retries == 0
        assert trace.error is None
