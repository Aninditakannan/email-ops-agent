import json
from typing import Any

from src.llm.client import LLMClient
from src.models.agent import LLMMessage, LLMResponse, TokenUsage


MOCK_RESPONSES = {
    "classifier": json.dumps({
        "category": "refund_request",
        "subcategory": "product_return",
        "urgency": "medium",
        "confidence": 0.92,
        "reasoning": "Customer explicitly requests a refund for a delivered product",
    }),
    "extractor": json.dumps({
        "customer_name": "Sarah Chen",
        "customer_email": "sarah.chen@example.com",
        "account_id": None,
        "order_id": "ORD-4521",
        "product": "Wireless Headphones Pro",
        "dates": [],
        "amounts": [79.99],
        "custom_fields": {},
        "confidence": 0.88,
    }),
    "router": json.dumps({
        "actions": ["lookup_customer", "lookup_order", "search_knowledge_base"],
        "reasoning": "Need to verify customer and order details, then check refund policy",
        "should_escalate": False,
        "escalation_reason": None,
        "response_tone": "empathetic",
        "confidence": 0.90,
    }),
    "responder": json.dumps({
        "subject": "Re: Refund for Wireless Headphones Pro (ORD-4521)",
        "body": (
            "Hi Sarah,\n\n"
            "Thank you for reaching out. I've reviewed your order ORD-4521 for the "
            "Wireless Headphones Pro ($79.99) and can confirm it is eligible for a full refund.\n\n"
            "Your refund of $79.99 will be processed to your original payment method within "
            "5-7 business days.\n\n"
            "Is there anything else I can help you with?\n\n"
            "Best regards,\nSupport Team"
        ),
        "confidence": 0.85,
        "internal_notes": "Premium customer, order within 30-day refund window",
    }),
}


class MockLLMClient(LLMClient):
    def __init__(self):
        self._call_count = 0
        self._call_log: list[dict[str, Any]] = []
        self._agent_order = ["classifier", "extractor", "router", "responder"]

    def model_name(self) -> str:
        return "mock-model"

    async def complete(
        self,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]] | None = None,
        output_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        agent_name = self._agent_order[min(self._call_count, len(self._agent_order) - 1)]

        self._call_log.append({
            "agent": agent_name,
            "messages": len(messages),
            "has_tools": tools is not None,
        })

        content = MOCK_RESPONSES.get(agent_name, '{"error": "unknown agent"}')
        self._call_count += 1

        return LLMResponse(
            content=content,
            tool_calls=[],
            usage=TokenUsage(input_tokens=500, output_tokens=200),
            model="mock-model",
        )
