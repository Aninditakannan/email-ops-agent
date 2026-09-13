from src.tools.case_manager import create_case, get_case, update_case
from src.tools.crm import lookup_customer, lookup_order
from src.tools.knowledge_base import search_knowledge_base
from src.tools.registry import ToolRegistry


def create_default_registry() -> ToolRegistry:
    registry = ToolRegistry()

    registry.register(
        name="lookup_customer",
        description="Look up customer details by email or name",
        parameters={
            "type": "object",
            "properties": {
                "email": {"type": "string", "description": "Customer email address"},
                "name": {"type": "string", "description": "Customer name"},
            },
        },
        handler=lookup_customer,
    )

    registry.register(
        name="lookup_order",
        description="Look up order details by order ID",
        parameters={
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "The order ID to look up"},
            },
            "required": ["order_id"],
        },
        handler=lookup_order,
    )

    registry.register(
        name="search_knowledge_base",
        description="Search the knowledge base for policies, procedures, and answers",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
            },
            "required": ["query"],
        },
        handler=search_knowledge_base,
    )

    registry.register(
        name="create_case",
        description="Create a new support case",
        parameters={
            "type": "object",
            "properties": {
                "email_id": {"type": "string", "description": "ID of the originating email"},
                "category": {"type": "string", "description": "Case category"},
                "urgency": {"type": "string", "description": "Urgency level"},
                "summary": {"type": "string", "description": "Brief case summary"},
            },
            "required": ["email_id", "category"],
        },
        handler=create_case,
    )

    registry.register(
        name="update_case",
        description="Update an existing support case",
        parameters={
            "type": "object",
            "properties": {
                "case_id": {"type": "string", "description": "Case ID to update"},
                "status": {"type": "string", "description": "New status"},
                "notes": {"type": "string", "description": "Notes to add"},
            },
            "required": ["case_id"],
        },
        handler=update_case,
    )

    registry.register(
        name="get_case",
        description="Get details of an existing support case",
        parameters={
            "type": "object",
            "properties": {
                "case_id": {"type": "string", "description": "Case ID to retrieve"},
            },
            "required": ["case_id"],
        },
        handler=get_case,
    )

    return registry
