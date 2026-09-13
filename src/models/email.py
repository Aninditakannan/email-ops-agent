from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class Urgency(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class InboundEmail(BaseModel):
    id: str
    sender: str
    recipient: str
    subject: str
    body: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    attachments: list[str] = Field(default_factory=list)
    headers: dict[str, str] = Field(default_factory=dict)


class EmailClassification(BaseModel):
    category: str
    subcategory: str | None = None
    urgency: Urgency = Urgency.MEDIUM
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str | None = None


class ExtractedEntities(BaseModel):
    customer_name: str | None = None
    customer_email: str | None = None
    account_id: str | None = None
    order_id: str | None = None
    product: str | None = None
    dates: list[str] = Field(default_factory=list)
    amounts: list[float] = Field(default_factory=list)
    custom_fields: dict[str, str] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
