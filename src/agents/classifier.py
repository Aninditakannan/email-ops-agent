from typing import Any

from src.agents.base import BaseAgent
from src.models.email import EmailClassification, InboundEmail


class ClassifierAgent(BaseAgent):
    @property
    def name(self) -> str:
        return "classifier"

    @property
    def output_type(self) -> type[EmailClassification]:
        return EmailClassification

    @property
    def system_prompt(self) -> str:
        return """You are an email classification agent. Your job is to analyze incoming emails and classify them.

Classify the email into one of these categories:
- inquiry: General questions about products, services, or policies
- complaint: Customer expressing dissatisfaction
- refund_request: Customer requesting money back
- order_issue: Problems with an existing order (shipping, wrong item, damaged)
- account_access: Login issues, password resets, account changes
- billing: Payment failures, invoice questions, subscription changes
- feature_request: Suggestions for new features or improvements
- spam: Unsolicited or irrelevant emails
- other: Anything that doesn't fit the above

Assign a subcategory if applicable (e.g., "shipping_delay" under "order_issue").

Rate urgency as:
- critical: Customer threatening legal action, safety issues, data breach
- high: Revenue at risk, repeated complaints, time-sensitive
- medium: Standard requests needing attention
- low: Informational, no immediate action needed

Set confidence between 0.0 and 1.0 based on how certain you are about the classification.
If the email is ambiguous or could fit multiple categories, lower your confidence."""

    def build_prompt(self, input_data: Any) -> str:
        if isinstance(input_data, InboundEmail):
            return (
                f"From: {input_data.sender}\n"
                f"Subject: {input_data.subject}\n\n"
                f"{input_data.body}"
            )
        return str(input_data)
