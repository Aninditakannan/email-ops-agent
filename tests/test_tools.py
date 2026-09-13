import pytest

from src.tools.case_manager import clear_cases, create_case, get_case, update_case
from src.tools.crm import lookup_customer, lookup_order
from src.tools.knowledge_base import search_knowledge_base
from src.tools.setup import create_default_registry


async def test_lookup_customer_by_email():
    result = await lookup_customer(email="sarah.chen@example.com")
    assert result["name"] == "Sarah Chen"
    assert result["account_tier"] == "premium"


async def test_lookup_customer_by_name():
    result = await lookup_customer(name="Mike")
    assert result["name"] == "Mike Johnson"


async def test_lookup_customer_not_found():
    result = await lookup_customer(email="nobody@example.com")
    assert "error" in result


async def test_lookup_order():
    result = await lookup_order(order_id="ORD-4521")
    assert result["product"] == "Wireless Headphones Pro"
    assert result["amount"] == 79.99
    assert result["refund_eligible"] is True


async def test_lookup_order_not_found():
    result = await lookup_order(order_id="ORD-9999")
    assert "error" in result


async def test_search_knowledge_base_refund():
    result = await search_knowledge_base(query="refund policy return money")
    assert len(result["results"]) > 0
    assert any("Refund" in r["title"] for r in result["results"])


async def test_search_knowledge_base_no_results():
    result = await search_knowledge_base(query="xyzzy quantum entanglement")
    assert len(result["results"]) == 0


async def test_case_lifecycle():
    clear_cases()

    created = await create_case(email_id="email-1", category="refund", urgency="high", summary="test")
    case_id = created["case_id"]
    assert case_id.startswith("CASE-")
    assert created["status"] == "new"

    fetched = await get_case(case_id)
    assert fetched["email_id"] == "email-1"
    assert fetched["category"] == "refund"

    updated = await update_case(case_id, status="in_progress", notes="Working on it")
    assert updated["status"] == "in_progress"

    clear_cases()


async def test_registry_call_unknown_tool():
    registry = create_default_registry()
    result = await registry.call("nonexistent_tool", {})
    assert "error" in result


async def test_registry_definitions():
    registry = create_default_registry()
    defs = registry.get_definitions()
    tool_names = [d["name"] for d in defs]
    assert "lookup_customer" in tool_names
    assert "lookup_order" in tool_names
    assert "search_knowledge_base" in tool_names
    assert "create_case" in tool_names
