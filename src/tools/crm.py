from typing import Any

MOCK_CUSTOMERS = {
    "sarah.chen@example.com": {
        "customer_id": "CUST-1001",
        "name": "Sarah Chen",
        "email": "sarah.chen@example.com",
        "account_tier": "premium",
        "lifetime_value": 2450.00,
        "open_cases": 1,
        "last_contact": "2024-11-15",
    },
    "mike.johnson@example.com": {
        "customer_id": "CUST-1002",
        "name": "Mike Johnson",
        "email": "mike.johnson@example.com",
        "account_tier": "standard",
        "lifetime_value": 340.00,
        "open_cases": 0,
        "last_contact": "2024-10-22",
    },
    "lisa.wang@example.com": {
        "customer_id": "CUST-1003",
        "name": "Lisa Wang",
        "email": "lisa.wang@example.com",
        "account_tier": "enterprise",
        "lifetime_value": 18500.00,
        "open_cases": 3,
        "last_contact": "2024-12-01",
    },
}

MOCK_ORDERS = {
    "ORD-4521": {
        "order_id": "ORD-4521",
        "customer_id": "CUST-1001",
        "product": "Wireless Headphones Pro",
        "amount": 79.99,
        "status": "delivered",
        "date": "2024-11-10",
        "refund_eligible": True,
    },
    "ORD-4522": {
        "order_id": "ORD-4522",
        "customer_id": "CUST-1002",
        "product": "USB-C Hub",
        "amount": 45.00,
        "status": "shipped",
        "date": "2024-11-28",
        "refund_eligible": False,
    },
    "ORD-4523": {
        "order_id": "ORD-4523",
        "customer_id": "CUST-1003",
        "product": "Enterprise License - Annual",
        "amount": 4999.00,
        "status": "active",
        "date": "2024-01-15",
        "refund_eligible": False,
    },
}


async def lookup_customer(email: str = "", name: str = "") -> dict[str, Any]:
    if email and email in MOCK_CUSTOMERS:
        return MOCK_CUSTOMERS[email]
    if name:
        for customer in MOCK_CUSTOMERS.values():
            if name.lower() in customer["name"].lower():
                return customer
    return {"error": "Customer not found", "query": {"email": email, "name": name}}


async def lookup_order(order_id: str) -> dict[str, Any]:
    if order_id in MOCK_ORDERS:
        return MOCK_ORDERS[order_id]
    return {"error": "Order not found", "order_id": order_id}
