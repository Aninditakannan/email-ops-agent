from typing import Any

from pydantic import BaseModel, Field

from src.agents.base import BaseAgent
from src.models.email import EmailClassification, ExtractedEntities


class ActionPlan(BaseModel):
    actions: list[str] = Field(
        description="Ordered list of tool actions to take (e.g., 'lookup_customer', 'search_knowledge_base', 'create_case')"
    )
    reasoning: str = Field(description="Why these actions were chosen")
    should_escalate: bool = Field(default=False, description="Whether to escalate to a human")
    escalation_reason: str | None = None
    response_tone: str = Field(
        default="professional",
        description="Tone for the response: professional, empathetic, apologetic, informational",
    )
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)


class RouterInput(BaseModel):
    classification: EmailClassification
    entities: ExtractedEntities


class RouterAgent(BaseAgent):
    @property
    def name(self) -> str:
        return "router"

    @property
    def output_type(self) -> type[ActionPlan]:
        return ActionPlan

    @property
    def system_prompt(self) -> str:
        return """You are a routing and decision agent. Based on the email classification and extracted entities, decide what actions to take.

Available tools/actions:
- lookup_customer: Look up customer details in the CRM by name or email
- lookup_order: Look up order details by order ID
- search_knowledge_base: Search the knowledge base for relevant policies or answers
- create_case: Create a support case in the ticketing system
- issue_refund: Initiate a refund for an order
- update_account: Update customer account details

Choose actions based on:
- inquiry → search_knowledge_base, then respond
- complaint → lookup_customer, create_case, respond with empathy
- refund_request → lookup_customer, lookup_order, check policy via search_knowledge_base, possibly issue_refund
- order_issue → lookup_order, create_case
- account_access → lookup_customer, update_account
- billing → lookup_customer, lookup_order

Set should_escalate=true when:
- The issue is critical urgency
- Multiple failed prior interactions are mentioned
- Legal language is used
- The request requires human judgment (policy exceptions, large refunds)

Set confidence based on how clear the correct action plan is."""

    def build_prompt(self, input_data: Any) -> str:
        if isinstance(input_data, RouterInput):
            entities = input_data.entities
            entity_summary = []
            if entities.customer_name:
                entity_summary.append(f"Customer: {entities.customer_name}")
            if entities.account_id:
                entity_summary.append(f"Account: {entities.account_id}")
            if entities.order_id:
                entity_summary.append(f"Order: {entities.order_id}")
            if entities.product:
                entity_summary.append(f"Product: {entities.product}")
            if entities.amounts:
                entity_summary.append(f"Amounts: {entities.amounts}")

            return (
                f"Classification: {input_data.classification.category}"
                f" / {input_data.classification.subcategory or 'none'}\n"
                f"Urgency: {input_data.classification.urgency}\n"
                f"Entities: {', '.join(entity_summary) if entity_summary else 'none extracted'}\n"
                f"Classification confidence: {input_data.classification.confidence}\n"
                f"Extraction confidence: {entities.confidence}"
            )
        return str(input_data)
