import uuid
from datetime import datetime
from typing import Any

from src.models.case import Case, CaseStatus

_cases: dict[str, Case] = {}


async def create_case(
    email_id: str,
    category: str,
    urgency: str = "medium",
    summary: str = "",
) -> dict[str, Any]:
    case_id = f"CASE-{uuid.uuid4().hex[:6].upper()}"
    case = Case(
        id=case_id,
        email_id=email_id,
        category=category,
        urgency=urgency,
        status=CaseStatus.NEW,
    )
    _cases[case_id] = case
    return {
        "case_id": case_id,
        "status": case.status.value,
        "created_at": case.created_at.isoformat(),
        "summary": summary,
    }


async def update_case(case_id: str, status: str = "", notes: str = "") -> dict[str, Any]:
    if case_id not in _cases:
        return {"error": "Case not found", "case_id": case_id}
    case = _cases[case_id]
    if status:
        case.status = CaseStatus(status)
    case.updated_at = datetime.utcnow()
    return {
        "case_id": case_id,
        "status": case.status.value,
        "updated_at": case.updated_at.isoformat(),
        "notes": notes,
    }


async def get_case(case_id: str) -> dict[str, Any]:
    if case_id not in _cases:
        return {"error": "Case not found", "case_id": case_id}
    return _cases[case_id].model_dump(mode="json")


def get_all_cases() -> list[dict[str, Any]]:
    return [c.model_dump(mode="json") for c in _cases.values()]


def clear_cases():
    _cases.clear()
