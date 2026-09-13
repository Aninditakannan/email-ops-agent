from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class CaseStatus(str, Enum):
    NEW = "new"
    IN_PROGRESS = "in_progress"
    AWAITING_REVIEW = "awaiting_review"
    RESOLVED = "resolved"
    ESCALATED = "escalated"


class CaseAction(BaseModel):
    tool_name: str
    tool_input: dict
    tool_output: dict
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    success: bool = True


class Case(BaseModel):
    id: str
    email_id: str
    category: str | None = None
    subcategory: str | None = None
    urgency: str = "medium"
    entities: dict = Field(default_factory=dict)
    status: CaseStatus = CaseStatus.NEW
    actions: list[CaseAction] = Field(default_factory=list)
    response_draft: str | None = None
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    escalation_reason: str | None = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
