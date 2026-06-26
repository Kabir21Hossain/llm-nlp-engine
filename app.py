"""FastAPI entry point for the Complaint Investigation Copilot.

Run locally with::

    uvicorn app:app --host 0.0.0.0 --port 8000 --reload

Endpoints:

* ``GET  /health``          -> liveness probe.
* ``POST /analyze-ticket``  -> deterministic ticket analysis pipeline.

The pipeline is composed of three pure services:

* ``services.classifier``   -> rule-based case-type classification.
* ``services.matcher``      -> transaction matching and evidence verdict.
* ``services.safety``       -> sanitisation and safe customer reply.
"""

from __future__ import annotations

import logging
import os
from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from schemas import (
    AnalyzeTicketRequest,
    AnalyzeTicketResponse,
    CaseType,
    Department,
    EvidenceVerdict,
    HealthResponse,
    ReasoningStep,
    Severity,
)
from services.classifier import ClassificationResult, classify, extract_amount
from services.matcher import match_transaction
from services.safety import build_customer_reply, safe_payment_text, sanitize_complaint


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(level=LOG_LEVEL)
logger = logging.getLogger("complaint-copilot")


# ---------------------------------------------------------------------------
# Routing tables (case_type -> department, severity, etc.)
# ---------------------------------------------------------------------------

DEPARTMENT_MAP: dict[CaseType, Department] = {
    CaseType.WRONG_TRANSFER: Department.DISPUTE_RESOLUTION,
    CaseType.PAYMENT_FAILED: Department.PAYMENTS_OPS,
    CaseType.DUPLICATE_PAYMENT: Department.PAYMENTS_OPS,
    CaseType.MERCHANT_SETTLEMENT_DELAY: Department.MERCHANT_OPERATIONS,
    CaseType.AGENT_CASH_IN_ISSUE: Department.AGENT_OPERATIONS,
    CaseType.PHISHING_OR_SOCIAL_ENGINEERING: Department.FRAUD_RISK,
    CaseType.REFUND_REQUEST: Department.CUSTOMER_SUPPORT,
    CaseType.OTHER: Department.CUSTOMER_SUPPORT,
}


# ---------------------------------------------------------------------------
# Severity / human review rules
# ---------------------------------------------------------------------------

HIGH_AMOUNT_THRESHOLD = 10_000.0


def _resolve_severity(
    case_type: CaseType,
    amount: float | None,
    *,
    evidence: EvidenceVerdict,
) -> Severity:
    """Apply the severity rules from the problem statement."""

    if case_type == CaseType.PHISHING_OR_SOCIAL_ENGINEERING:
        return Severity.CRITICAL

    if case_type == CaseType.WRONG_TRANSFER:
        return Severity.HIGH

    if amount is not None and amount > HIGH_AMOUNT_THRESHOLD:
        return Severity.HIGH

    if case_type in {CaseType.MERCHANT_SETTLEMENT_DELAY}:
        return Severity.HIGH if amount and amount > HIGH_AMOUNT_THRESHOLD else Severity.MEDIUM

    if case_type in {CaseType.PAYMENT_FAILED, CaseType.REFUND_REQUEST, CaseType.DUPLICATE_PAYMENT}:
        return Severity.MEDIUM

    if case_type == CaseType.AGENT_CASH_IN_ISSUE:
        return Severity.MEDIUM

    # Default for `other`.
    if evidence == EvidenceVerdict.INCONSISTENT and amount and amount > HIGH_AMOUNT_THRESHOLD:
        return Severity.HIGH

    return Severity.LOW


def _requires_human_review(
    case_type: CaseType,
    amount: float | None,
    *,
    evidence: EvidenceVerdict,
) -> bool:
    """Apply the human-review rules from the problem statement."""

    if case_type in {
        CaseType.WRONG_TRANSFER,
        CaseType.PHISHING_OR_SOCIAL_ENGINEERING,
    }:
        return True

    if amount is not None and amount > HIGH_AMOUNT_THRESHOLD:
        return True

    if evidence == EvidenceVerdict.INSUFFICIENT_DATA:
        return True

    # Dispute-style cases that require manual reconciliation.
    if case_type == CaseType.DUPLICATE_PAYMENT and evidence != EvidenceVerdict.INCONSISTENT:
        return True

    return False


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def _reasoning_steps(
    raw_complaint: str,
    sanitized_complaint: str,
    classification: ClassificationResult,
    match_result,
    amount: float | None,
    severity: Severity,
    department: Department,
    human_review_required: bool,
) -> List[ReasoningStep]:
    """Build the deterministic reasoning trace returned to the client."""

    steps: List[ReasoningStep] = []

    steps.append(
        ReasoningStep(
            step="sanitize_complaint",
            detail=(
                "Prompt-injection defense applied; "
                f"length {len(raw_complaint)} -> {len(sanitized_complaint)}."
            ),
        )
    )

    if classification.matched_keyword:
        steps.append(
            ReasoningStep(
                step="classify_case_type",
                detail=(
                    f"Matched keyword '{classification.matched_keyword}' -> "
                    f"case_type={classification.case_type.value} "
                    f"(confidence={classification.confidence:.2f})."
                ),
            )
        )
    else:
        steps.append(
            ReasoningStep(
                step="classify_case_type",
                detail="No keyword matched; defaulting to case_type=other.",
            )
        )

    if amount is not None:
        steps.append(
            ReasoningStep(
                step="extract_amount",
                detail=f"Detected amount {amount:.2f} in complaint text.",
            )
        )

    steps.append(
        ReasoningStep(
            step="match_transaction",
            detail=match_result.rationale,
        )
    )

    steps.append(
        ReasoningStep(
            step="evidence_verdict",
            detail=f"Verdict computed as {match_result.verdict.value}.",
        )
    )

    steps.append(
        ReasoningStep(
            step="route_department",
            detail=f"case_type={classification.case_type.value} -> department={department.value}.",
        )
    )

    steps.append(
        ReasoningStep(
            step="assign_severity",
            detail=f"Severity assigned as {severity.value}.",
        )
    )

    steps.append(
        ReasoningStep(
            step="human_review_required",
            detail=f"human_review_required={human_review_required}.",
        )
    )

    return steps


def analyze_ticket(payload: AnalyzeTicketRequest) -> AnalyzeTicketResponse:
    """Run the analysis pipeline synchronously."""

    sanitized = sanitize_complaint(payload.complaint)
    classification = classify(sanitized)
    amount = extract_amount(sanitized)

    match_result = match_transaction(
        sanitized,
        classification.case_type,
        payload.transaction_history,
    )

    severity = _resolve_severity(
        classification.case_type,
        amount,
        evidence=match_result.verdict,
    )

    human_review = _requires_human_review(
        classification.case_type,
        amount,
        evidence=match_result.verdict,
    )

    department = DEPARTMENT_MAP[classification.case_type]

    reply = build_customer_reply(
        classification.case_type,
        human_review_required=human_review,
    )
    reply = safe_payment_text(reply)

    reasoning = _reasoning_steps(
        payload.complaint,
        sanitized,
        classification,
        match_result,
        amount,
        severity,
        department,
        human_review,
    )

    return AnalyzeTicketResponse(
        ticket_id=payload.ticket_id,
        case_type=classification.case_type,
        relevant_transaction_id=match_result.transaction_id,
        evidence_verdict=match_result.verdict,
        department=department,
        severity=severity,
        human_review_required=human_review,
        reasoning=reasoning,
        customer_reply=reply,
        confidence=classification.confidence,
    )


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Complaint Investigation Copilot",
    version="1.0.0",
    description=(
        "Deterministic FastAPI service that triages customer complaints, "
        "matches them to transaction history and produces safe responses."
    ),
)


def _sanitize_validation_errors(errors: list) -> list:
    """Strip non-JSON-serializable values (e.g. exception objects in ctx) from validation errors."""

    cleaned = []
    for err in errors:
        safe = {k: v for k, v in err.items() if k != "ctx"}
        ctx = err.get("ctx")
        if isinstance(ctx, dict):
            safe["ctx"] = {k: str(v) for k, v in ctx.items()}
        cleaned.append(safe)
    return cleaned


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Convert validation errors to a clean 422 response."""

    detail = _sanitize_validation_errors(exc.errors())
    logger.warning("Validation error: %s", detail)
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": detail},
    )


@app.exception_handler(HTTPException)
async def _http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Pass-through handler that also logs the error."""

    if exc.status_code >= 500:
        logger.exception("Unhandled HTTPException: %s", exc.detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail},
        headers=exc.headers,
    )


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler that returns 500 for unexpected failures."""

    logger.exception("Unexpected error: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"},
    )


@app.get("/health", response_model=HealthResponse, tags=["meta"])
async def health() -> HealthResponse:
    """Liveness probe used by orchestrators and uptime checks."""

    return HealthResponse(status="ok")


@app.post(
    "/analyze-ticket",
    response_model=AnalyzeTicketResponse,
    tags=["copilot"],
    responses={
        400: {"description": "Malformed JSON"},
        422: {"description": "Empty complaint or schema violation"},
        500: {"description": "Unexpected server error"},
    },
)
async def analyze_ticket_endpoint(payload: AnalyzeTicketRequest) -> AnalyzeTicketResponse:
    """Run the complaint analysis pipeline.

    The endpoint returns a :class:`AnalyzeTicketResponse` describing the
    recommended routing for the complaint. The complaint text is treated as
    untrusted input; no part of the request body is allowed to override the
    business rules implemented in the service layer.
    """

    try:
        return analyze_ticket(payload)
    except ValueError as exc:
        # Pydantic validation that fails at the field level arrives through
        # ``RequestValidationError`` (422). Runtime validation problems
        # (e.g. empty complaint slipped through sanitisation) are surfaced as
        # 422 too.
        logger.warning("Rejected analyze-ticket request: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc


def _json_decode_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return a 400 for malformed JSON bodies."""

    logger.warning("Malformed JSON: %s", exc)
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": "Malformed JSON payload"},
    )


# FastAPI does not expose JSON-decode errors as a built-in exception class in
# all versions. Registering the handler is safe even if the exception is
# exposed under a different name in the current FastAPI version.
try:
    from fastapi.exceptions import JSONDecodeError as _FastAPIJSONDecodeError  # type: ignore
    app.add_exception_handler(_FastAPIJSONDecodeError, _json_decode_error_handler)
except ImportError:  # pragma: no cover - older FastAPI
    from starlette.exceptions import HTTPException as _StarletteHTTPException  # type: ignore
    # Starlette raises ``json.JSONDecodeError`` which inherits from ``ValueError``.
    # Pydantic surfaces those as ``RequestValidationError`` already.


if __name__ == "__main__":  # pragma: no cover - convenience entry point
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host=host, port=port, reload=False)