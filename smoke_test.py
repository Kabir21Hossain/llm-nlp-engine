"""Smoke-test harness for the Complaint Investigation Copilot.

Run with::

    python smoke_test.py

It exercises both endpoints against the live ASGI app and prints a
compact summary of the results. The script exits non-zero on failure.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

from fastapi.testclient import TestClient

from app import app


SAMPLE_TRANSACTIONS = [
    {
        "transaction_id": "TX-1001",
        "timestamp": "2026-06-20T10:15:00Z",
        "amount": 5000.0,
        "currency": "BDT",
        "type": "transfer_out",
        "status": "success",
        "counterparty": "01712000000",
    },
    {
        "transaction_id": "TX-1002",
        "timestamp": "2026-06-21T08:00:00Z",
        "amount": 5000.0,
        "currency": "BDT",
        "type": "transfer_out",
        "status": "success",
        "counterparty": "01712000000",
    },
    {
        "transaction_id": "TX-1003",
        "timestamp": "2026-06-22T12:30:00Z",
        "amount": 1500.0,
        "currency": "BDT",
        "type": "payment",
        "status": "failed",
        "counterparty": "merchant_acme",
    },
]


def _hr(title: str) -> None:
    print("\n=== " + title + " ===")


def main() -> int:
    client = TestClient(app)

    _hr("GET /health")
    health = client.get("/health")
    print("status:", health.status_code, "body:", health.json())
    assert health.status_code == 200

    _hr("POST /analyze-ticket (duplicate payment)")
    resp = client.post(
        "/analyze-ticket",
        json={
            "ticket_id": "TCK-1",
            "complaint": "I was charged twice for 5000 taka, doibar kata hoyeche",
            "transaction_history": SAMPLE_TRANSACTIONS,
        },
    )
    print("status:", resp.status_code)
    print(json.dumps(resp.json(), indent=2, ensure_ascii=False))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["case_type"] == "duplicate_payment"
    assert body["evidence_verdict"] == "consistent"
    assert body["relevant_transaction_id"] is not None

    _hr("POST /analyze-ticket (payment failed, history matches)")
    resp = client.post(
        "/analyze-ticket",
        json={
            "ticket_id": "TCK-2",
            "complaint": "Payment failed but taka kata gechhe, please refund",
            "transaction_history": SAMPLE_TRANSACTIONS,
        },
    )
    print("status:", resp.status_code)
    body = resp.json()
    print("case_type:", body["case_type"], "verdict:", body["evidence_verdict"], "tx:", body["relevant_transaction_id"])
    assert resp.status_code == 200
    assert body["case_type"] == "payment_failed"
    assert body["evidence_verdict"] == "consistent"
    assert body["relevant_transaction_id"] == "TX-1003"

    _hr("POST /analyze-ticket (phishing)")
    resp = client.post(
        "/analyze-ticket",
        json={
            "ticket_id": "TCK-3",
            "complaint": "Someone asked for my OTP over a fake sms, please help",
            "transaction_history": [],
        },
    )
    print("status:", resp.status_code)
    body = resp.json()
    print("case_type:", body["case_type"], "severity:", body["severity"], "human_review:", body["human_review_required"])
    assert resp.status_code == 200
    assert body["case_type"] == "phishing_or_social_engineering"
    assert body["severity"] == "critical"
    assert body["human_review_required"] is True
    assert "OTP" in body["customer_reply"] or "PIN" in body["customer_reply"]

    _hr("POST /analyze-ticket (empty complaint -> 422)")
    resp = client.post(
        "/analyze-ticket",
        json={
            "ticket_id": "TCK-4",
            "complaint": "   ",
            "transaction_history": [],
        },
    )
    print("status:", resp.status_code)
    assert resp.status_code == 422, resp.text

    _hr("POST /analyze-ticket (malformed JSON -> 422)")
    resp = client.post(
        "/analyze-ticket",
        content=b"{not json",
        headers={"content-type": "application/json"},
    )
    print("status:", resp.status_code)
    assert resp.status_code in (400, 422), resp.text

    print("\nAll smoke tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
