"""Pydantic schemas for the Complaint Investigation Copilot API.

These models define the exact request and response contract described in
the hackathon problem statement.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class CaseType(str, Enum):
    """Allowed case_type values."""

    WRONG_TRANSFER = "wrong_transfer"
    PAYMENT_FAILED = "payment_failed"
    REFUND_REQUEST = "refund_request"
    DUPLICATE_PAYMENT = "duplicate_payment"
    MERCHANT_SETTLEMENT_DELAY = "merchant_settlement_delay"
    AGENT_CASH_IN_ISSUE = "agent_cash_in_issue"
    PHISHING_OR_SOCIAL_ENGINEERING = "phishing_or_social_engineering"
    OTHER = "other"


class Department(str, Enum):
    """Allowed department values."""

    DISPUTE_RESOLUTION = "dispute_resolution"
    PAYMENTS_OPS = "payments_ops"
    MERCHANT_OPERATIONS = "merchant_operations"
    AGENT_OPERATIONS = "agent_operations"
    FRAUD_RISK = "fraud_risk"
    CUSTOMER_SUPPORT = "customer_support"


class EvidenceVerdict(str, Enum):
    """Verdict of comparing complaint claims to transaction history."""

    CONSISTENT = "consistent"
    INCONSISTENT = "inconsistent"
    INSUFFICIENT_DATA = "insufficient_data"


class Severity(str, Enum):
    """Severity buckets used for triage."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class TransactionType(str, Enum):
    """Supported transaction types in the customer history."""

    TRANSFER_OUT = "transfer_out"
    TRANSFER_IN = "transfer_in"
    PAYMENT = "payment"
    REFUND = "refund"
    MERCHANT_PAYMENT = "merchant_payment"
    SETTLEMENT = "settlement"
    CASH_IN = "cash_in"
    CASH_OUT = "cash_out"
    FEE = "fee"
    OTHER = "other"


class TransactionStatus(str, Enum):
    """Lifecycle status of a transaction."""

    SUCCESS = "success"
    FAILED = "failed"
    PENDING = "pending"
    REVERSED = "reversed"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class Transaction(BaseModel):
    """A single transaction in the customer's history."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(..., min_length=1, description="Unique transaction identifier.")
    timestamp: datetime = Field(..., description="When the transaction occurred.")
    amount: float = Field(..., description="Signed transaction amount.")
    currency: str = Field(default="BDT", min_length=3, max_length=3)
    type: TransactionType = Field(default=TransactionType.OTHER)
    status: TransactionStatus = Field(default=TransactionStatus.UNKNOWN)
    counterparty: Optional[str] = Field(default=None, description="Counterparty name or ID.")
    description: Optional[str] = Field(default=None, description="Free-text description.")


class CustomerContext(BaseModel):
    """Optional metadata about the customer that submitted the complaint."""

    model_config = ConfigDict(extra="forbid")

    customer_id: Optional[str] = None
    full_name: Optional[str] = None
    account_number: Optional[str] = None
    phone: Optional[str] = None


class AnalyzeTicketRequest(BaseModel):
    """POST /analyze-ticket request body."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(..., min_length=1, description="Complaint ticket identifier.")
    complaint: str = Field(..., description="Raw customer complaint text.")
    language: Optional[str] = Field(
        default=None,
        description="Optional language hint such as 'en', 'bn' or 'banglish'.",
    )
    customer: Optional[CustomerContext] = Field(default=None)
    transaction_history: List[Transaction] = Field(
        default_factory=list,
        description="Recent transactions for the customer.",
    )

    @field_validator("complaint")
    @classmethod
    def _complaint_not_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("complaint must not be empty")
        return value


class ReasoningStep(BaseModel):
    """A single step in the deterministic reasoning trace."""

    step: str
    detail: str


class AnalyzeTicketResponse(BaseModel):
    """POST /analyze-ticket response body."""

    ticket_id: str
    case_type: CaseType
    relevant_transaction_id: Optional[str] = None
    evidence_verdict: EvidenceVerdict
    department: Department
    severity: Severity
    human_review_required: bool
    reasoning: List[ReasoningStep] = Field(default_factory=list)
    customer_reply: Optional[str] = Field(
        default=None,
        description="Safe auto-generated reply for the customer.",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Classifier confidence score in [0,1].",
    )


class HealthResponse(BaseModel):
    """GET /health response body."""

    status: str = "ok"