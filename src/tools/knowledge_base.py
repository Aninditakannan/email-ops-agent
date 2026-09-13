from typing import Any

MOCK_ARTICLES = [
    {
        "id": "KB-001",
        "title": "Refund Policy",
        "content": (
            "Customers may request a full refund within 30 days of delivery for any reason. "
            "After 30 days, refunds are only issued for defective products. "
            "Refunds are processed within 5-7 business days to the original payment method. "
            "Enterprise license refunds require manager approval."
        ),
        "tags": ["refund", "return", "policy", "money back"],
    },
    {
        "id": "KB-002",
        "title": "Shipping Policy",
        "content": (
            "Standard shipping takes 5-7 business days. Express shipping takes 2-3 business days. "
            "Free shipping on orders over $50. "
            "International orders may take 10-15 business days and are subject to customs fees. "
            "Tracking numbers are emailed within 24 hours of shipment."
        ),
        "tags": ["shipping", "delivery", "tracking", "transit"],
    },
    {
        "id": "KB-003",
        "title": "Account Recovery",
        "content": (
            "Customers can reset their password via the 'Forgot Password' link on the login page. "
            "If they no longer have access to their email, they should contact support with their "
            "account ID and a photo ID for manual verification. "
            "Account recovery takes 1-2 business days for manual cases."
        ),
        "tags": ["account", "password", "login", "access", "recovery"],
    },
    {
        "id": "KB-004",
        "title": "Product Warranty",
        "content": (
            "All electronics come with a 1-year manufacturer warranty covering defects. "
            "Extended warranty (2 additional years) is available for purchase within 30 days of order. "
            "Warranty claims require proof of purchase and a description of the defect. "
            "Replacement units ship within 3-5 business days after claim approval."
        ),
        "tags": ["warranty", "defect", "replacement", "guarantee"],
    },
    {
        "id": "KB-005",
        "title": "Billing & Subscriptions",
        "content": (
            "Subscriptions renew automatically on the anniversary date. "
            "Customers can cancel anytime; access continues until the end of the billing period. "
            "Failed payments are retried 3 times over 7 days before the account is suspended. "
            "Invoice history is available in the account dashboard under Billing."
        ),
        "tags": ["billing", "subscription", "payment", "invoice", "cancel"],
    },
]


async def search_knowledge_base(query: str) -> dict[str, Any]:
    query_lower = query.lower()
    scored = []
    for article in MOCK_ARTICLES:
        score = 0
        for tag in article["tags"]:
            if tag in query_lower:
                score += 2
        title_words = article["title"].lower().split()
        for word in title_words:
            if word in query_lower:
                score += 1
        if score > 0:
            scored.append((score, article))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = [item for _, item in scored[:3]]

    if not results:
        return {"results": [], "query": query, "message": "No matching articles found"}
    return {"results": results, "query": query}
