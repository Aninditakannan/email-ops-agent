import pytest

from src.agents.classifier import ClassifierAgent
from src.agents.extractor import ExtractionInput, ExtractorAgent
from src.models.email import EmailClassification, InboundEmail
from tests.mock_llm import MockLLMClient


@pytest.fixture
def mock_llm():
    return MockLLMClient()


@pytest.fixture
def sample_email():
    return InboundEmail(
        id="test-001",
        sender="sarah.chen@example.com",
        recipient="support@company.com",
        subject="Refund request",
        body="I want a refund for order ORD-4521.",
    )


async def test_classifier_agent(mock_llm, sample_email):
    agent = ClassifierAgent(llm=mock_llm)

    assert agent.name == "classifier"
    result = await agent.execute(sample_email)

    assert result.output.category == "refund_request"
    assert result.output.urgency == "medium"
    assert result.confidence == 0.92
    assert result.trace.agent_name == "classifier"
    assert result.trace.usage.total_tokens == 700
    assert result.trace.latency_ms >= 0
    assert result.trace.error is None


async def test_extractor_agent(mock_llm, sample_email):
    mock_llm._call_count = 1

    classification = EmailClassification(
        category="refund_request",
        subcategory="product_return",
        urgency="medium",
        confidence=0.92,
    )
    extraction_input = ExtractionInput(email=sample_email, classification=classification)

    agent = ExtractorAgent(llm=mock_llm)
    result = await agent.execute(extraction_input)

    assert result.output.customer_name == "Sarah Chen"
    assert result.output.order_id == "ORD-4521"
    assert 79.99 in result.output.amounts
    assert result.confidence == 0.88


async def test_agent_trace_structure(mock_llm, sample_email):
    agent = ClassifierAgent(llm=mock_llm)
    result = await agent.execute(sample_email)

    trace = result.trace
    assert trace.agent_name == "classifier"
    assert trace.model == "mock-model"
    assert trace.retries == 0
    assert trace.usage.input_tokens == 500
    assert trace.usage.output_tokens == 200
