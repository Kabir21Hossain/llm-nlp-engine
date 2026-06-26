"""Deterministic rule-based complaint classifier.

The classifier intentionally avoids any LLM call: it is fully deterministic,
auditable, and safe to run inside the request hot-path. It supports English,
Bangla and Banglish keyword detection per the hackathon specification.

Public surface:

    classify(complaint_text) -> ClassificationResult

``ClassificationResult`` exposes the chosen ``CaseType``, the matched keyword
that triggered the decision and a confidence score in ``[0, 1]``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Tuple

from schemas import CaseType


# ---------------------------------------------------------------------------
# Keyword dictionaries
# ---------------------------------------------------------------------------

# Order matters: phishing/or_fraud is checked first because phishing signals
# (otp, pin, password, scam, fraud) frequently co-occur with transfer
# complaints. The classifier returns the first case_type that matches.
KEYWORD_RULES: List[Tuple[CaseType, Tuple[str, ...]]] = [
    (
        CaseType.PHISHING_OR_SOCIAL_ENGINEERING,
        (
            # English
            "otp", "pin", "password", "scam", "fraud", "suspicious call",
            "fake sms", "phishing", "social engineering", "impersonat",
            "share code", "verification code", "one time password",
            # Bangla
            "পিন", "ওটিপি", "পাসওয়ার্ড", "পাসওয়ার্ড", "প্রতারণা",
            "ভুয়া", "লিংক", "লিঙ্ক", "এসএমএস", "ঠকবাজি", "ফাঁদ",
            # Banglish
            "otp diliam", "pin diliam", "password dilam", "scam hoyechi",
            "fraud hoyeche", "trik shokh", "fake link", "click korechi",
            "sms eshechilo", "link e click", "phishing link",
        ),
    ),
    (
        CaseType.WRONG_TRANSFER,
        (
            # English
            "wrong number", "wrong transfer", "wrong account", "sent to wrong",
            "mistaken transfer", "sent by mistake", "accidentally sent",
            "transfer to wrong", "incorrect recipient",
            # Bangla
            "ভুল নাম্বার", "ভুল নম্বর", "ভুল নম্বরে", "ভুল একাউন্ট",
            "ভুল আইডি", "ভুল প্রাপক", "ভুল করে পাঠিয়েছি",
            "ভুল করে টাকা", "ভুল ট্রান্সফার",
            # Banglish
            "vul number", "bhul number", "vul transfer", "bhul transfer",
            "vul account", "bhul account", "vul e transfer", "vul kore",
            "wrong number e", "mistake e transfer", "vul manush",
        ),
    ),
    (
        CaseType.DUPLICATE_PAYMENT,
        (
            # English
            "charged twice", "charged two times", "duplicate payment",
            "double charge", "double charged", "paid twice", "deducted twice",
            "two transactions", "same amount twice",
            # Bangla
            "দুইবার কাটা", "দুইবার চার্জ", "দুইবার ডেবিট", "দুইবার কেটেছে",
            "দুইবার টাকা কেটেছে", "একই পেমেন্ট দুইবার",
            # Banglish
            "doibar kata", "duibar kata", "two times kata", "2 bar kata",
            "duplicate hoyeche", "doibar charge", "double charge hoyeche",
        ),
    ),
    (
        CaseType.PAYMENT_FAILED,
        (
            # English
            "payment failed", "transaction failed", "failed but deducted",
            "deducted but failed", "money deducted but", "amount deducted but",
            "payment unsuccessful", "could not pay", "did not receive",
            "payment pending", "not received", "fail hoyeche",
            # Bangla
            "পেমেন্ট ব্যর্থ", "পেমেন্ট ফেইল", "পেমেন্ট ফেল", "লেনদেন ব্যর্থ",
            "টাকা কাটা গেছে", "টাকা কেটে নিয়েছে", "কিন্তু পেমেন্ট হয়নি",
            "পেমেন্ট হয়নি", "পণ্য পাইনি", "পেমেন্ট সফল হয়নি",
            # Banglish
            "payment fail", "payment failed", "taka kata gechhe",
            "taka kete niyechhe", "taka kata geche", "paiso kata gechhe",
            "parlo na", "hoy nai", "hoyni", "success hoy nai",
        ),
    ),
    (
        CaseType.REFUND_REQUEST,
        (
            # English
            "refund", "money back", "return my money", "please refund",
            "want refund", "need refund", "refund request", "cancel payment",
            "reimburse",
            # Bangla
            "ফেরত", "ফেরত দিন", "টাকা ফেরত", "রিফান্ড", "টাকা ফেরত চাই",
            "ফেরত চাই", "ফেরত দেবেন", "ফেরত পাব",
            # Banglish
            "ferot", "ferot din", "taka ferot", "refund chai", "refund din",
            "taka pabo", "paiso ferot", "ferot chai",
        ),
    ),
    (
        CaseType.MERCHANT_SETTLEMENT_DELAY,
        (
            # English
            "settlement", "merchant payment pending", "merchant settlement",
            "merchant payout", "settlement pending", "merchant not paid",
            "shop settlement", "vendor settlement", "settlement delay",
            # Bangla
            "মার্চেন্ট পেমেন্ট", "মার্চেন্ট সেটেলমেন্ট", "সেটেলমেন্ট",
            "দোকানের পেমেন্ট", "মার্চেন্ট পেমেন্ট আটকে",
            # Banglish
            "merchant payment", "settlement delay", "shop er payment",
            "merchant er payment", "payout hoyni", "merchant payout",
        ),
    ),
    (
        CaseType.AGENT_CASH_IN_ISSUE,
        (
            # English
            "cash in", "cash-in", "agent deposit", "agent cash in",
            "deposit through agent", "agent number", "agent er", "cash in issue",
            # Bangla
            "এজেন্ট ক্যাশ ইন", "ক্যাশ ইন", "এজেন্ট ডিপোজিট",
            "এজেন্টের মাধ্যমে", "এজেন্ট নম্বর",
            # Banglish
            "cash in", "cash-in", "agent cash in", "agent deposit",
            "agent er maddhome", "agent number e", "agent diye",
        ),
    ),
]


@dataclass(frozen=True)
class ClassificationResult:
    """Outcome of running the deterministic classifier."""

    case_type: CaseType
    matched_keyword: str
    matched_rule: str
    confidence: float


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    """Lower-case and collapse whitespace while preserving Unicode characters.

    Both Bangla and Banglish text rely on Unicode, so we keep the original
    case-folding behaviour only for ASCII. We also strip stray punctuation
    that would interfere with naive ``in`` matching.
    """

    lowered = text.lower()
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


def _amount_from_text(text: str) -> float | None:
    """Extract the first currency-like amount mentioned in ``text``.

    Matches patterns like ``5000``, ``5,000``, ``5,000.50``, ``5000 taka``,
    ``৳5000``. Returns ``None`` when no amount is found.
    """

    patterns = [
        r"(?:bdt|tk|taka|৳|paiso)?\s*([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)",
        r"([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)\s*(?:bdt|tk|taka|৳)",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            raw = match.group(1).replace(",", "")
            try:
                return float(raw)
            except ValueError:
                continue
    return None


# ---------------------------------------------------------------------------
# Classification entry point
# ---------------------------------------------------------------------------


def _matches(rule_keywords: Iterable[str], text: str) -> str | None:
    """Return the first keyword from ``rule_keywords`` found in ``text``."""

    for keyword in rule_keywords:
        # Use word-boundary matching for ASCII tokens to avoid spurious
        # matches (e.g. ``pin`` inside ``pink``). For non-ASCII tokens we
        # fall back to substring matching because Unicode word boundaries
        # are script-specific.
        if not keyword:
            continue
        if re.match(r"^[a-z0-9\s\-]+$", keyword):
            pattern = r"(?<![a-z0-9])" + re.escape(keyword) + r"(?![a-z0-9])"
            if re.search(pattern, text):
                return keyword
        else:
            if keyword in text:
                return keyword
    return None


def classify(complaint_text: str) -> ClassificationResult:
    """Classify ``complaint_text`` into a :class:`CaseType`.

    The classifier is deterministic: identical input always yields identical
    output. If no rule matches, the ``other`` case type is returned with a
    confidence score of ``0.0``.
    """

    if complaint_text is None or not complaint_text.strip():
        return ClassificationResult(
            case_type=CaseType.OTHER,
            matched_keyword="",
            matched_rule="fallback",
            confidence=0.0,
        )

    text = _normalize(complaint_text)

    for case_type, keywords in KEYWORD_RULES:
        matched = _matches(keywords, text)
        if matched:
            # Base confidence is 0.7. Add 0.1 when an amount is detected
            # alongside the keyword, capped at 0.95.
            confidence = 0.7
            if _amount_from_text(text) is not None:
                confidence = min(0.95, confidence + 0.1)
            return ClassificationResult(
                case_type=case_type,
                matched_keyword=matched,
                matched_rule=case_type.value,
                confidence=confidence,
            )

    return ClassificationResult(
        case_type=CaseType.OTHER,
        matched_keyword="",
        matched_rule="fallback",
        confidence=0.0,
    )


def extract_amount(complaint_text: str) -> float | None:
    """Public helper used by other services to pull an amount from text."""

    return _amount_from_text(_normalize(complaint_text))


__all__ = [
    "ClassificationResult",
    "classify",
    "extract_amount",
]
