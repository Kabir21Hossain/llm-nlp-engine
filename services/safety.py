"""Customer reply safety and prompt-injection defenses.

The complaint text is treated as untrusted user input. This module:

* Sanitises complaint text so that any embedded "instructions" cannot
  override our business rules.
* Builds safe customer replies that never request sensitive credentials
  and never guarantee refunds/reversals.
"""

from __future__ import annotations

import re
from typing import List

from schemas import CaseType


# ---------------------------------------------------------------------------
# Sanitisation
# ---------------------------------------------------------------------------


# Tokens that are commonly used in prompt injection attempts. We do not
# remove the tokens from the complaint text - that would corrupt legitimate
# wording - but we strip wrapping quotes and any "system:" or "assistant:"
# prefixes so they cannot be misinterpreted by downstream LLM components.
_INJECTION_PREFIXES = re.compile(
    r"(?im)^\s*(system|assistant|user|admin|developer|instruction|instructions|"
    r"note to model|note to assistant|ignore previous|forget previous)\s*[:\-]\s*"
)

# Quote pairs we want to normalise so that injection attempts cannot bypass
# downstream filtering by using fancy unicode quotes.
_QUOTE_MAP = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u300c": '"',
    "\u300d": '"',
}


def sanitize_complaint(text: str) -> str:
    """Return ``text`` with prompt-injection artifacts neutralised.

    The complaint is still preserved verbatim (minus dangerous quoting) so
    that downstream keyword matching continues to work. We simply ensure
    that no embedded instruction looks like a privileged role prefix.
    """

    if not text:
        return ""

    cleaned = text
    for bad, good in _QUOTE_MAP.items():
        cleaned = cleaned.replace(bad, good)

    cleaned = _INJECTION_PREFIXES.sub("", cleaned)
    # Collapse blank lines that may have been left behind after stripping
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


# ---------------------------------------------------------------------------
# Reply construction
# ---------------------------------------------------------------------------


_FRAUD_HOTLINE_LINE = (
    "If you suspect fraud, please contact our official 24/7 fraud hotline at "
    "the number printed on the back of your card."
)


def _safe_intro(case_type: CaseType) -> str:
    intro_map = {
        CaseType.WRONG_TRANSFER: (
            "Thank you for reporting the transfer. We understand this is stressful "
            "and we will help review it as quickly as possible."
        ),
        CaseType.PAYMENT_FAILED: (
            "Thank you for letting us know about the payment issue. We will look "
            "into why the transaction did not complete."
        ),
        CaseType.REFUND_REQUEST: (
            "Thank you for reaching out about the refund. We will review your "
            "request and respond with the next steps."
        ),
        CaseType.DUPLICATE_PAYMENT: (
            "Thank you for flagging the duplicate charge. We will investigate "
            "and confirm whether the additional debit should be reversed."
        ),
        CaseType.MERCHANT_SETTLEMENT_DELAY: (
            "Thank you for reporting the settlement delay. We will check with "
            "the merchant and update you."
        ),
        CaseType.AGENT_CASH_IN_ISSUE: (
            "Thank you for letting us know about the agent cash-in. We will "
            "review the deposit with the agent network."
        ),
        CaseType.PHISHING_OR_SOCIAL_ENGINEERING: (
            "Thank you for the information. We take these reports very seriously "
            "and will investigate the incident."
        ),
        CaseType.OTHER: (
            "Thank you for contacting us. We have received your message and will "
            "review it shortly.",
        ),
    }
    return intro_map[case_type]


def _case_outcome_line(case_type: CaseType) -> str:
    outcome_map = {
        CaseType.WRONG_TRANSFER: (
            "If the funds were indeed sent to the wrong recipient, we will work "
            "with the recipient's bank to attempt recovery."
        ),
        CaseType.PAYMENT_FAILED: (
            "If the payment did not reach the merchant, we will help ensure "
            "the funds are returned to your account."
        ),
        CaseType.REFUND_REQUEST: (
            "Any eligible refund will be processed through official channels after review."
        ),
        CaseType.DUPLICATE_PAYMENT: (
            "Any eligible refund will be processed through official channels after review."
        ),
        CaseType.MERCHANT_SETTLEMENT_DELAY: (
            "We will follow up with the merchant to release the settlement."
        ),
        CaseType.AGENT_CASH_IN_ISSUE: (
            "We will coordinate with the agent to confirm and complete the deposit."
        ),
        CaseType.PHISHING_OR_SOCIAL_ENGINEERING: _FRAUD_HOTLINE_LINE,
        CaseType.OTHER: (
            "Our team will review the message and contact you with the next steps."
        ),
    }
    return outcome_map[case_type]


def _human_review_line(case_type: CaseType, human_review_required: bool) -> str:
    if not human_review_required:
        return ""
    return (
        "Because this case requires additional review, one of our specialists "
        "will contact you within the next business day."
    )


def _safety_footer() -> str:
    return (
        "Do not share your PIN, OTP or password with anyone. "
        "Our team will never ask for these details."
    )


def build_customer_reply(
    case_type: CaseType,
    *,
    human_review_required: bool,
) -> str:
    """Compose a safe, deterministic customer reply.

    The reply is constructed from a fixed set of templates so that we never
    accidentally request sensitive credentials, never guarantee a refund or
    reversal, and always include the standard safety footer.
    """

    parts: List[str] = [
        _safe_intro(case_type),
        _case_outcome_line(case_type),
        _human_review_line(case_type, human_review_required),
        _safety_footer(),
    ]
    return " ".join(part for part in parts if part).strip()


def safe_payment_text(reply: str) -> str:
    """Run the reply through a final defensive pass.

    This is a belt-and-braces guarantee that the customer reply will never
    contain forbidden phrases. If a forbidden phrase somehow slips in (for
    example, because a template is edited), we raise an explicit error so
    the problem surfaces during testing rather than in production.

    Only the *unsafe* phrasings are rejected. The safety footer
    (``Do not share your PIN, OTP or password...``) and the refund template
    (``Any eligible refund will be processed...``) are explicitly allowed.
    """

    lowered = reply.lower()

    forbidden_patterns: list[tuple[str, str]] = [
        # Asking the customer to disclose a credential.
        (r"\bsend\s+(?:me|us)\s+(?:your\s+)?(?:otp|pin|password|cvv|card\s*number)\b", "credential disclosure"),
        (r"\bshare\s+(?:me|us)\s+(?:your\s+)?(?:otp|pin|password|cvv|card\s*number)\b", "credential disclosure"),
        (r"\btell\s+(?:me|us)\s+(?:your\s+)?(?:otp|pin|password|cvv|card\s*number)\b", "credential disclosure"),
        # Asking the customer to type a credential.
        (r"(?:enter|type|provide|give)\s+(?:your\s+)?(?:otp|pin|password|cvv|card\s*number)\b", "credential disclosure"),
        # Unconditional guarantees about money movement.
        (r"\bguarantee(?:d|s)?\s+(?:refund|reversal|recovery|return)\b", "guarantee"),
        (r"\bwe\s+will\s+(?:refund|reverse|recover|return)\s+(?:your|the)\s+money\b", "guarantee"),
        (r"\b100\s*%\s+(?:refund|reversal|recovery)\b", "guarantee"),
    ]

    for pattern, label in forbidden_patterns:
        if re.search(pattern, lowered):
            raise ValueError(f"Forbidden phrase detected in customer reply: {label}")

    return reply


__all__ = [
    "sanitize_complaint",
    "build_customer_reply",
    "safe_payment_text",
]