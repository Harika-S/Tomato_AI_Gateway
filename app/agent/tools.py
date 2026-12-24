"""M8: mock orders database + refund tools for the Tomato refund agent.

Only this module uses mock data (per spec); everything else is real.
"""
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

# ------------------------------------------------------------------
# Seed data: realistic customers, orders and refund records
# ------------------------------------------------------------------

_NOW = datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc)


def _days_ago(n: int) -> datetime:
    return _NOW - timedelta(days=n)


def _seed() -> dict:
    customers = {
        "CUST-1001": {
            "customer_id": "CUST-1001", "name": "Priya Sharma",
            "email": "priya.sharma@example.com", "phone": "+91 98765 43210",
            "orders": ["ORD-5001", "ORD-5002"],
        },
        "CUST-1002": {
            "customer_id": "CUST-1002", "name": "Rahul Verma",
            "email": "rahul.verma@example.com", "phone": "+91 98111 22334",
            "orders": ["ORD-5003"],
        },
        "CUST-1003": {
            "customer_id": "CUST-1003", "name": "Aisha Khan",
            "email": "aisha.khan@example.com", "phone": "+91 90000 11122",
            "orders": ["ORD-5004", "ORD-5005"],
        },
    }
    orders = {
        "ORD-5001": {
            "order_id": "ORD-5001", "customer_id": "CUST-1001",
            "status": "delivered", "order_date": _days_ago(5),
            "amount_inr": 1849.00,
            "items": ["Tomato Premium Pack 5kg", "Basil Fresh 100g"],
        },
        "ORD-5002": {
            "order_id": "ORD-5002", "customer_id": "CUST-1001",
            "status": "delivered", "order_date": _days_ago(45),
            "amount_inr": 640.00,
            "items": ["Cherry Tomatoes 500g"],
        },
        "ORD-5003": {
            "order_id": "ORD-5003", "customer_id": "CUST-1002",
            "status": "in_transit", "order_date": _days_ago(2),
            "amount_inr": 2350.50,
            "items": ["Tomato Paste 1kg x3"],
        },
        "ORD-5004": {
            "order_id": "ORD-5004", "customer_id": "CUST-1003",
            "status": "delivered", "order_date": _days_ago(10),
            "amount_inr": 12500.00,
            "items": ["Organic Vegetable Basket (Monthly)", "Cold-Pressed Juice Set"],
        },
        "ORD-5005": {
            "order_id": "ORD-5005", "customer_id": "CUST-1003",
            "status": "cancelled", "order_date": _days_ago(1),
            "amount_inr": 320.00,
            "items": ["Tomato Ketchup 500g"],
        },
    }
    refunds = {
        "REF-9001": {
            "refund_id": "REF-9001", "order_id": "ORD-5004",
            "customer_id": "CUST-1003", "amount_inr": 12500.00,
            "status": "processed", "reason": "duplicate delivery",
            "created_at": _days_ago(9),
        },
    }
    return {"customers": customers, "orders": orders, "refunds": refunds}


MOCK_DB: dict = _seed()


def reset_mock_db() -> None:
    """Seed script: restore the mock database to its initial state."""
    global MOCK_DB
    MOCK_DB = _seed()


# ------------------------------------------------------------------
# Refund policy
# ------------------------------------------------------------------

REFUND_WINDOW_DAYS = 30
MAX_REFUND_AMOUNT_INR = 15_000.0


def _order_refunded(order_id: str) -> bool:
    return any(r["order_id"] == order_id for r in MOCK_DB["refunds"].values())


def get_order_status(order_id: str) -> dict:
    """Tool: fetch an order's status, date, amount and items."""
    order = MOCK_DB["orders"].get(order_id)
    if order is None:
        return {"found": False, "error": f"order {order_id} not found"}
    return {
        "found": True,
        "order_id": order["order_id"],
        "customer_id": order["customer_id"],
        "status": order["status"],
        "order_date": order["order_date"].date().isoformat(),
        "days_since_order": int((_NOW - order["order_date"]).total_seconds() // 86400),
        "amount_inr": order["amount_inr"],
        "items": order["items"],
        "already_refunded": _order_refunded(order_id),
    }


def check_refund_eligibility(order_id: str) -> dict:
    """Tool: decide refund eligibility under the Tomato refund policy."""
    order = MOCK_DB["orders"].get(order_id)
    if order is None:
        return {"order_id": order_id, "eligible": False,
                "reason": f"order {order_id} not found"}
    days = int((_NOW - order["order_date"]).total_seconds() // 86400)
    reasons = []
    if order["status"] != "delivered":
        reasons.append(
            f"order status is '{order['status']}' — refunds apply to delivered orders only"
        )
    if days > REFUND_WINDOW_DAYS:
        reasons.append(f"outside the {REFUND_WINDOW_DAYS}-day refund window ({days} days since order)")
    if order["amount_inr"] > MAX_REFUND_AMOUNT_INR:
        reasons.append("order amount exceeds the automatic refund limit — needs manual review")
    if _order_refunded(order_id):
        reasons.append("this order has already been refunded")
    return {
        "order_id": order_id,
        "eligible": not reasons,
        "reasons": reasons or ["order qualifies for an automatic refund"],
        "refund_amount_inr": order["amount_inr"] if not reasons else 0.0,
        "policy": {"refund_window_days": REFUND_WINDOW_DAYS,
                   "max_automatic_refund_inr": MAX_REFUND_AMOUNT_INR},
    }


def create_refund(order_id: str, reason: str) -> dict:
    """Tool: record a refund for an eligible order."""
    eligibility = check_refund_eligibility(order_id)
    if not eligibility["eligible"]:
        return {"created": False, "order_id": order_id,
                "reasons": eligibility["reasons"]}
    order = MOCK_DB["orders"][order_id]
    refund_id = f"REF-{9000 + len(MOCK_DB['refunds']) + 1}"
    MOCK_DB["refunds"][refund_id] = {
        "refund_id": refund_id, "order_id": order_id,
        "customer_id": order["customer_id"],
        "amount_inr": order["amount_inr"],
        "status": "processed", "reason": reason or "customer request",
        "created_at": _NOW,
    }
    return {"created": True, "refund_id": refund_id, "order_id": order_id,
            "amount_inr": order["amount_inr"], "status": "processed"}


def get_customer_orders(email_or_id: str) -> dict:
    """Tool: list a customer's orders by email or customer id."""
    needle = email_or_id.lower()
    for cust in MOCK_DB["customers"].values():
        if needle in (cust["email"].lower(), cust["customer_id"].lower(),
                      cust["name"].lower()):
            orders = [
                get_order_status(oid) for oid in cust["orders"]
            ]
            return {"found": True, "customer_id": cust["customer_id"],
                    "name": cust["name"], "orders": orders}
    return {"found": False, "error": f"no customer found for {email_or_id}"}


# OpenAI function/tool definitions exposed to the model
TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Look up a Tomato order by order id (e.g. ORD-5001). Returns status, date, amount and items.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "The order id, e.g. ORD-5001"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": "Check whether an order is eligible for a refund under the Tomato refund policy (30-day window, delivered orders, limits).",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_refund",
            "description": "Create a refund record for an eligible order. Only call after check_refund_eligibility returned eligible=true.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string", "description": "Short refund reason"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer_orders",
            "description": "List a customer's orders by email, customer id or name.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email_or_id": {"type": "string"},
                },
                "required": ["email_or_id"],
            },
        },
    },
]

TOOL_IMPLEMENTATIONS: dict[str, Callable[..., Any]] = {
    "get_order_status": get_order_status,
    "check_refund_eligibility": check_refund_eligibility,
    "create_refund": create_refund,
    "get_customer_orders": get_customer_orders,
}


SYSTEM_PROMPT = (
    "You are Tomato Support's refund-resolution assistant. Help customers "
    "with order and refund questions. ALWAYS use the provided tools to look "
    "up real order data before answering; never invent orders or refund "
    "outcomes. Explain refund decisions clearly, citing the policy: refunds "
    "only for delivered orders within 30 days of the order date and up to "
    "Rs 15,000 automatic limit; amounts above that need manual review. If a "
    "refund is eligible, call create_refund. Be concise and empathetic. "
    "Do not ask for or repeat sensitive personal information."
)
