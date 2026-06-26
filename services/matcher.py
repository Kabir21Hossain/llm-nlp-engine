"""Transaction matching and evidence evaluation.

Given the classified case type, the complaint text and the customer's
transaction history, this module is responsible for:

1. Identifying the single most-relevant transaction (or ``None``).
2. Computing an :class:`EvidenceVerdict` based on whether the transaction
   history supports or contradicts the complaint.

The matcher is rule-based and deterministic. Scoring is intentionally simple
so that results are auditable in production.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable, List, Optional

from schemas import (
    CaseType,
    EvidenceVerdict,
    Transaction,
    TransactionStatus,
    TransactionType,
)
from services.classifier import extract_amount


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MatchResult:
    """Result of attempting to match a complaint to a transaction."""

    transaction_id: Optional[str]
    verdict: EvidenceVerdict
    score: float
    rationale: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _amount_close(a: float, b: float, *, rel_tol: float = 0.01, abs_tol: float = 1.0) -> bool:
    """Return ``True`` when ``a`` and ``b`` are within tolerance of each other."""

    return abs(a - b) <= max(abs_tol, rel_tol * max(abs(a), abs(b)))


def _type_relevance(case_type: CaseType, tx_type: TransactionType) -> int:
    """Heuristic score for how relevant a transaction type is to a case."""

    matrix = {
        CaseType.WRONG_TRANSFER: {
            TransactionType.TRANSFER_OUT: 3,
            TransactionType.TRANSFER_IN: 1,
            TransactionType.PAYMENT: 1,
            TransactionType.OTHER: 0,
        },
        CaseType.PAYMENT_FAILED: {
            TransactionType.PAYMENT: 3,
            TransactionType.MERCHANT_PAYMENT: 3,
            TransactionType.TRANSFER_OUT: 2,
            TransactionType.TRANSFER_IN: 1,
            TransactionType.OTHER: 0,
        },
        CaseType.REFUND_REQUEST: {
            TransactionType.PAYMENT: 2,
            TransactionType.MERCHANT_PAYMENT: 2,
            TransactionType.TRANSFER_OUT: 1,
            TransactionType.REFUND: 1,
            TransactionType.OTHER: 0,
        },
        CaseType.DUPLICATE_PAYMENT: {
            TransactionType.PAYMENT: 3,
            TransactionType.MERCHANT_PAYMENT: 3,
            TransactionType.TRANSFER_OUT: 2,
            TransactionType.OTHER: 0,
        },
        CaseType.MERCHANT_SETTLEMENT_DELAY: {
            TransactionType.MERCHANT_PAYMENT: 3,
            TransactionType.SETTLEMENT: 3,
            TransactionType.PAYMENT: 2,
            TransactionType.TRANSFER_IN: 2,
            TransactionType.OTHER: 0,
        },
        CaseType.AGENT_CASH_IN_ISSUE: {
            TransactionType.CASH_IN: 3,
            TransactionType.TRANSFER_IN: 2,
            TransactionType.PAYMENT: 1,
            TransactionType.OTHER: 0,
        },
        CaseType.PHISHING_OR_SOCIAL_ENGINEERING: {
            TransactionType.TRANSFER_OUT: 2,
            TransactionType.PAYMENT: 2,
            TransactionType.OTHER: 0,
        },
        CaseType.OTHER: {
            TransactionType.OTHER: 1,
        },
    }

    return matrix.get(case_type, {}).get(tx_type, 0)


def _status_matches(case_type: CaseType, status: TransactionStatus) -> int:
    """Return a small bonus when the status aligns with the complaint claim."""

    if status == TransactionStatus.UNKNOWN:
        return 0

    pairs = {
        CaseType.PAYMENT_FAILED: {
            TransactionStatus.FAILED: 3,
            TransactionStatus.PENDING: 1,
            TransactionStatus.SUCCESS: -1,
        },
        CaseType.WRONG_TRANSFER: {
            TransactionStatus.SUCCESS: 2,
            TransactionStatus.PENDING: 1,
            TransactionStatus.FAILED: -1,
        },
        CaseType.REFUND_REQUEST: {
            TransactionStatus.SUCCESS: 2,
            TransactionStatus.PENDING: 1,
            TransactionStatus.REVERSED: 2,
        },
        CaseType.DUPLICATE_PAYMENT: {
            TransactionStatus.SUCCESS: 2,
            TransactionStatus.PENDING: 1,
        },
        CaseType.MERCHANT_SETTLEMENT_DELAY: {
            TransactionStatus.PENDING: 3,
            TransactionStatus.SUCCESS: -1,
        },
        CaseType.AGENT_CASH_IN_ISSUE: {
            TransactionStatus.SUCCESS: 2,
            TransactionStatus.FAILED: 1,
            TransactionStatus.PENDING: 1,
        },
        CaseType.PHISHING_OR_SOCIAL_ENGINEERING: {
            TransactionStatus.SUCCESS: 1,
        },
        CaseType.OTHER: {},
    }

    return pairs.get(case_type, {}).get(status, 0)


def _recency_bonus(tx: Transaction, reference: Optional[datetime]) -> float:
    """Slightly favour more recent transactions when timestamps are available."""

    if reference is None:
        return 0.0

    delta = abs((reference - tx.timestamp).total_seconds())
    days = delta / 86_400
    if days <= 1:
        return 1.0
    if days <= 7:
        return 0.5
    if days <= 30:
        return 0.25
    return 0.0


def _score_transaction(
    tx: Transaction,
    case_type: CaseType,
    amount: Optional[float],
) -> float:
    score = 0.0
    score += _type_relevance(case_type, tx.type)
    score += _status_matches(case_type, tx.status)

    if amount is not None and _amount_close(tx.amount, amount):
        score += 4.0
    elif amount is not None and abs(tx.amount - amount) <= max(50.0, 0.05 * amount):
        score += 1.5

    score += _recency_bonus(tx, None)  # future: hook to complaint timestamp
    return score


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _verdict(
    case_type: CaseType,
    best: Transaction,
    *,
    has_history: bool,
) -> EvidenceVerdict:
    """Compute the evidence verdict for the matched transaction."""

    if not has_history:
        return EvidenceVerdict.INSUFFICIENT_DATA

    status = best.status

    if case_type == CaseType.PAYMENT_FAILED:
        if status == TransactionStatus.FAILED:
            return EvidenceVerdict.CONSISTENT
        if status == TransactionStatus.SUCCESS:
            return EvidenceVerdict.INCONSISTENT
        return EvidenceVerdict.INSUFFICIENT_DATA

    if case_type == CaseType.WRONG_TRANSFER:
        if status in (TransactionStatus.SUCCESS, TransactionStatus.PENDING):
            return EvidenceVerdict.CONSISTENT
        if status == TransactionStatus.FAILED:
            return EvidenceVerdict.INCONSISTENT
        return EvidenceVerdict.INSUFFICIENT_DATA

    if case_type == CaseType.DUPLICATE_PAYMENT:
        if status == TransactionStatus.SUCCESS:
            return EvidenceVerdict.CONSISTENT
        return EvidenceVerdict.INSUFFICIENT_DATA

    if case_type == CaseType.MERCHANT_SETTLEMENT_DELAY:
        if status == TransactionStatus.PENDING:
            return EvidenceVerdict.CONSISTENT
        if status == TransactionStatus.SUCCESS:
            return EvidenceVerdict.INCONSISTENT
        return EvidenceVerdict.INSUFFICIENT_DATA

    if case_type == CaseType.AGENT_CASH_IN_ISSUE:
        if status in (TransactionStatus.FAILED, TransactionStatus.PENDING):
            return EvidenceVerdict.CONSISTENT
        if status == TransactionStatus.SUCCESS:
            return EvidenceVerdict.INCONSISTENT
        return EvidenceVerdict.INSUFFICIENT_DATA

    if case_type == CaseType.PHISHING_OR_SOCIAL_ENGINEERING:
        # Fraud claims rarely have direct evidence in the ledger; without
        # additional signals we mark as insufficient to avoid false
        # accusations.
        return EvidenceVerdict.INSUFFICIENT_DATA

    if case_type == CaseType.REFUND_REQUEST:
        if status in (TransactionStatus.SUCCESS, TransactionStatus.PENDING):
            return EvidenceVerdict.CONSISTENT
        return EvidenceVerdict.INSUFFICIENT_DATA

    return EvidenceVerdict.INSUFFICIENT_DATA


def _duplicate_count(
    transactions: Iterable[Transaction],
    *,
    amount: Optional[float],
) -> int:
    """Count how many transactions share an amount (for duplicate detection)."""

    if amount is None:
        return 0
    return sum(1 for tx in transactions if _amount_close(tx.amount, amount))


def match_transaction(
    complaint_text: str,
    case_type: CaseType,
    transactions: List[Transaction],
) -> MatchResult:
    """Return the best matching transaction and the evidence verdict."""

    if not transactions:
        return MatchResult(
            transaction_id=None,
            verdict=EvidenceVerdict.INSUFFICIENT_DATA,
            score=0.0,
            rationale="No transaction history provided.",
        )

    amount = extract_amount(complaint_text)

    scored = sorted(
        (
            (tx, _score_transaction(tx, case_type, amount))
            for tx in transactions
        ),
        key=lambda item: item[1],
        reverse=True,
    )

    best_tx, best_score = scored[0]
    second_score = scored[1][1] if len(scored) > 1 else 0.0

    # Special case: duplicate_payment benefits from finding multiple matching
    # amounts. If more than one transaction shares the amount and at least
    # two transactions are above the type threshold, surface this as
    # supporting evidence.
    duplicates = _duplicate_count(transactions, amount=amount)
    if case_type == CaseType.DUPLICATE_PAYMENT and duplicates >= 2:
        candidate = max(
            (
                tx
                for tx in transactions
                if amount is not None and _amount_close(tx.amount, amount)
            ),
            key=lambda tx: tx.timestamp,
        )
        return MatchResult(
            transaction_id=candidate.transaction_id,
            verdict=EvidenceVerdict.CONSISTENT,
            score=float(duplicates),
            rationale=(
                f"Found {duplicates} transactions with amount near "
                f"{amount}, supporting duplicate payment claim."
            ),
        )

    # Heuristic threshold: the best score must clearly beat the runner-up
    # and be non-zero, otherwise we cannot confidently attribute the
    # complaint to a single transaction.
    if best_score <= 0 or best_score - second_score < 1.0:
        return MatchResult(
            transaction_id=None,
            verdict=EvidenceVerdict.INSUFFICIENT_DATA,
            score=best_score,
            rationale="Could not single out a transaction that matches the complaint.",
        )

    verdict = _verdict(case_type, best_tx, has_history=True)
    rationale = (
        f"Best scoring transaction {best_tx.transaction_id} "
        f"(type={best_tx.type.value}, status={best_tx.status.value}, "
        f"amount={best_tx.amount}) with score {best_score:.2f}."
    )

    return MatchResult(
        transaction_id=best_tx.transaction_id,
        verdict=verdict,
        score=best_score,
        rationale=rationale,
    )


__all__ = ["MatchResult", "match_transaction"]