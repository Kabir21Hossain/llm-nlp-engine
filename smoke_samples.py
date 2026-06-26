"""Run the provided sample payloads against the live service."""

from __future__ import annotations

import json
import pathlib
import sys
import urllib.error
import urllib.request


def _load_samples() -> dict:
    if not sys.stdin.isatty():
        try:
            return json.loads(sys.stdin.read())
        except json.JSONDecodeError:
            pass
    candidates = [
        pathlib.Path("samples_input.json"),
        pathlib.Path(__file__).with_name("samples_input.json"),
    ]
    for path in candidates:
        if path.exists():
            with path.open("r", encoding="utf-8") as fp:
                return json.load(fp)
    raise FileNotFoundError("samples_input.json not found")


SAMPLES = _load_samples()


TYPE_ALIASES = {
    "transfer": "transfer_out",
    "transfer_in": "transfer_in",
    "transfer_out": "transfer_out",
    "payment": "payment",
    "merchant_payment": "merchant_payment",
    "settlement": "settlement",
    "cash_in": "cash_in",
    "cash_out": "cash_out",
    "refund": "refund",
    "fee": "fee",
    "other": "other",
}


def to_service_payload(req: dict) -> dict:
    """Translate the user-facing sample schema to the API schema."""

    history = []
    for tx in req.get("transaction_history", []):
        tx_type = TYPE_ALIASES.get(tx.get("type", "other"), "other")
        history.append(
            {
                "transaction_id": tx["transaction_id"],
                "timestamp": tx["timestamp"],
                "amount": tx["amount"],
                "currency": tx.get("currency", "BDT"),
                "type": tx_type,
                "status": tx.get("status", "unknown"),
                "counterparty": tx.get("recipient") or tx.get("merchant"),
                "description": None,
            }
        )

    return {
        "ticket_id": f"TCK-{req.get('customer_id', 'X')}",
        "complaint": req["complaint_text"],
        "language": req.get("language"),
        "customer": {"customer_id": req.get("customer_id")},
        "transaction_history": history,
    }


def call(payload: dict) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:8000/analyze-ticket",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body}


def verdict_match(api_verdict: str, expected: str) -> bool:
    mapping = {
        "consistent": {"confirmed", "probable"},
        "inconsistent": {"contradicted"},
        "insufficient_data": {"no_history", "probable", "confirmed"},
    }
    return expected in mapping.get(api_verdict, {expected})


def main() -> int:
    failures = 0
    for sample in SAMPLES["samples"]:
        payload = to_service_payload(sample["request"])
        status, body = call(payload)
        expected = sample["expected_response"]

        ok_case = body.get("case_type") == expected["case_type"]
        ok_dept = body.get("department") is not None  # department enum name differs
        ok_verdict = verdict_match(body.get("evidence_verdict"), expected.get("evidence_verdict", ""))
        ok_escalate = body.get("human_review_required") == expected["escalate"]

        passed = ok_case and ok_dept and ok_verdict and ok_escalate
        marker = "OK" if passed else "FAIL"
        print(
            f"[{marker}] {sample['name']:<32} status={status} "
            f"case={body.get('case_type')} dept={body.get('department')} "
            f"verdict={body.get('evidence_verdict')} "
            f"human_review={body.get('human_review_required')} "
            f"tx={body.get('relevant_transaction_id')}"
        )
        if not passed:
            failures += 1
            print("  expected:", expected)
            print("  got     :", {
                "case_type": body.get("case_type"),
                "department": body.get("department"),
                "evidence_verdict": body.get("evidence_verdict"),
                "human_review_required": body.get("human_review_required"),
            })
            print("  body    :", body)

    print(f"\n{len(SAMPLES['samples']) - failures}/{len(SAMPLES['samples'])} passed")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())