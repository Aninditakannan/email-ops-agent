from typing import Any

from pydantic import BaseModel

from src.agents.base import BaseAgent
from src.models.email import EmailClassification, ExtractedEntities, InboundEmail


class ExtractionInput(BaseModel):
    email: InboundEmail
    classification: EmailClassification


class ExtractorAgent(BaseAgent):
    @property
    def name(self) -> str:
        return "extractor"

    @property
    def output_type(self) -> type[ExtractedEntities]:
        return ExtractedEntities

    @property
    def system_prompt(self) -> str:
        return """You are an entity extraction agent. Your job is to extract structured information from emails.

Extract the following when present:
- customer_name: The sender's full name
- customer_email: Their email address
- account_id: Any account or customer ID mentioned
- order_id: Any order or transaction ID mentioned
- product: Product or service names referenced
- dates: Any dates mentioned (as strings in YYYY-MM-DD format)
- amounts: Any monetary amounts mentioned (as floats, e.g., 79.99)
- custom_fields: Any other structured data as key-value pairs

Set confidence between 0.0 and 1.0:
- High (0.8-1.0): All key entities clearly stated in the email
- Medium (0.5-0.8): Some entities inferred or partially present
- Low (0.0-0.5): Very little structured data found

Only extract what is explicitly stated or strongly implied. Do not guess or fabricate entities."""

    def build_prompt(self, input_data: Any) -> str:
        if isinstance(input_data, ExtractionInput):
            return (
                f"Email classified as: {input_data.classification.category}"
                f" ({input_data.classification.subcategory or 'no subcategory'})\n"
                f"Urgency: {input_data.classification.urgency}\n\n"
                f"From: {input_data.email.sender}\n"
                f"Subject: {input_data.email.subject}\n\n"
                f"{input_data.email.body}"
            )
        return str(input_data)
