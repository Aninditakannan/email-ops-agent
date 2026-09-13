import time
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ReviewDecision(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    MODIFY = "modify"


class ReviewItem(BaseModel):
    pipeline_id: str
    email_id: str
    response_subject: str = ""
    response_body: str = ""
    overall_confidence: float = 0.0
    escalation_reason: str | None = None
    classification: dict[str, Any] = Field(default_factory=dict)
    entities: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)
    decision: ReviewDecision | None = None
    reviewer_notes: str | None = None
    modified_response: str | None = None


class ReviewQueue:
    def __init__(self):
        self._queue: dict[str, ReviewItem] = {}

    def add(self, item: ReviewItem):
        self._queue[item.pipeline_id] = item

    def get(self, pipeline_id: str) -> ReviewItem | None:
        return self._queue.get(pipeline_id)

    def list_pending(self) -> list[ReviewItem]:
        return [
            item for item in self._queue.values()
            if item.decision is None
        ]

    def decide(
        self,
        pipeline_id: str,
        decision: ReviewDecision,
        reviewer_notes: str | None = None,
        modified_response: str | None = None,
    ) -> ReviewItem | None:
        item = self._queue.get(pipeline_id)
        if not item:
            return None
        item.decision = decision
        item.reviewer_notes = reviewer_notes
        if modified_response:
            item.modified_response = modified_response
        return item

    def stats(self) -> dict[str, int]:
        pending = sum(1 for i in self._queue.values() if i.decision is None)
        approved = sum(1 for i in self._queue.values() if i.decision == ReviewDecision.APPROVE)
        rejected = sum(1 for i in self._queue.values() if i.decision == ReviewDecision.REJECT)
        modified = sum(1 for i in self._queue.values() if i.decision == ReviewDecision.MODIFY)
        return {
            "total": len(self._queue),
            "pending": pending,
            "approved": approved,
            "rejected": rejected,
            "modified": modified,
        }
