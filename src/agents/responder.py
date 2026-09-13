from typing import Any

from pydantic import BaseModel, Field

from src.agents.base import BaseAgent
from src.agents.router import ActionPlan
from src.models.email import EmailClassification, ExtractedEntities, InboundEmail


class DraftResponse(BaseModel):
    subject: str = Field(description="Response email subject line")
    body: str = Field(description="Response email body")
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    internal_notes: str | None = Field(
        default=None, description="Notes for the support team, not sent to customer"
    )


class ResponderInput(BaseModel):
    email: InboundEmail
    classification: EmailClassification
    entities: ExtractedEntities
    action_plan: ActionPlan
    tool_results: dict[str, Any] = Field(default_factory=dict)


class ResponderAgent(BaseAgent):
    @property
    def name(self) -> str:
        return "responder"

    @property
    def output_type(self) -> type[DraftResponse]:
        return DraftResponse

    @property
    def system_prompt(self) -> str:
        return """You are a customer response agent. Your job is to draft a professional email response based on the full context of the customer's email, classification, extracted information, and any tool results.

Guidelines:
- Be concise but thorough — address every point the customer raised
- Match the response_tone from the action plan (professional, empathetic, apologetic, informational)
- Reference specific details (order IDs, amounts, dates) from the extracted entities
- If tool results include relevant information, incorporate it naturally
- Never fabricate information — if you don't have data, say you'll follow up
- Include next steps when applicable
- Keep subject lines short and relevant

Set confidence based on:
- High (0.8-1.0): Clear situation, all data available, straightforward response
- Medium (0.5-0.8): Some ambiguity, partial data, judgment calls needed
- Low (0.0-0.5): Missing critical info, complex situation, likely needs human review

Add internal_notes for anything the support team should know but shouldn't be in the customer email."""

    def build_prompt(self, input_data: Any) -> str:
        if isinstance(input_data, ResponderInput):
            sections = [
                f"ORIGINAL EMAIL:\nFrom: {input_data.email.sender}\n"
                f"Subject: {input_data.email.subject}\n\n{input_data.email.body}",
                f"\nCLASSIFICATION: {input_data.classification.category}"
                f" / {input_data.classification.subcategory or 'none'}"
                f" (urgency: {input_data.classification.urgency})",
                f"\nEXTRACTED ENTITIES:",
            ]

            entities = input_data.entities
            if entities.customer_name:
                sections.append(f"  Customer: {entities.customer_name}")
            if entities.order_id:
                sections.append(f"  Order: {entities.order_id}")
            if entities.amounts:
                sections.append(f"  Amounts: {entities.amounts}")

            sections.append(f"\nACTION PLAN: {', '.join(input_data.action_plan.actions)}")
            sections.append(f"Tone: {input_data.action_plan.response_tone}")

            if input_data.tool_results:
                sections.append("\nTOOL RESULTS:")
                for tool_name, result in input_data.tool_results.items():
                    sections.append(f"  {tool_name}: {result}")

            return "\n".join(sections)
        return str(input_data)
