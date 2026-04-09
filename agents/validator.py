"""
Validator utilities for the agentic pathway system.

Includes a strict deterministic credit-counting function (no LLMs / no randomness).
"""

from __future__ import annotations

import re
from decimal import Decimal, ROUND_HALF_UP
from typing import Iterable, Mapping, Union


NumberLike = Union[int, float, Decimal, str]
CourseLike = Union[str, Mapping[str, object]]


def _parse_decimal_number(num_str: str) -> Decimal:
    """
    Parse a numeric string into a Decimal with strict validation.

    Deterministic rules:
    - Only plain base-10 digits with an optional decimal point are allowed.
    - Credits must be between 0 and 60 (inclusive).
    """
    if num_str is None:
        raise ValueError("num_str cannot be None")

    s = str(num_str).strip()
    if not re.fullmatch(r"\d+(?:\.\d+)?", s):
        raise ValueError(f"Invalid credit number format: {num_str!r}")

    value = Decimal(s)
    if value < 0 or value > 60:
        raise ValueError(f"Credit out of range [0, 60]: {value}")
    return value


_CREDIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Matches: "3 credits", "3 credit", "3.5 credits"
    re.compile(r"(?i)\bcredits?\b\s*[:=]?\s*(\d+(?:\.\d+)?)\b"),
    # Matches: "3 cr", "3 credits"
    re.compile(r"(?i)\b(\d+(?:\.\d+)?)\s*(?:credits?|cr)\b"),
    # Matches: "(3) cr", "(3.0) credits"
    re.compile(r"(?i)\(\s*(\d+(?:\.\d+)?)\s*\)\s*(?:credits?|cr)\b"),
    # Matches: "ECTS 6" or "6 ECTS"
    re.compile(r"(?i)\bects?\b\s*[:=]?\s*(\d+(?:\.\d+)?)\b"),
    re.compile(r"(?i)\b(\d+(?:\.\d+)?)\s*ects?\b"),
)


def extract_credit_value(text: str) -> Decimal:
    """
    Strict deterministic extraction of a single credit value from text.

    Rules:
    - Extracts all numeric candidates matching common credit notations.
    - If multiple different values are found, raises ValueError (ambiguous).
    - If no value is found, returns Decimal('0').
    """
    if text is None:
        raise ValueError("text cannot be None")

    s = str(text).strip()
    if not s:
        return Decimal("0")

    candidates: list[Decimal] = []
    for pat in _CREDIT_PATTERNS:
        for m in pat.finditer(s):
            raw_num = m.group(1)
            candidates.append(_parse_decimal_number(raw_num))

    if not candidates:
        return Decimal("0")

    # Deduplicate while preserving deterministic selection behavior.
    unique = sorted({c for c in candidates})
    if len(unique) != 1:
        # Ambiguity -> fail fast.
        formatted = ", ".join(str(u) for u in unique)
        raise ValueError(f"Ambiguous credit count in text; candidates=[{formatted}]")

    return unique[0]


def count_total_credits(items: Iterable[CourseLike], credit_key: str = "credits") -> Decimal:
    """
    Deterministically compute total credits from items.

    Each item can be:
    - a string (parsed via extract_credit_value)
    - a mapping containing credit_key (supports int/float/Decimal/str)

    Returns a Decimal quantized to 2 decimal places (ROUND_HALF_UP).
    """
    total = Decimal("0")
    for item in items:
        if isinstance(item, Mapping):
            raw = item.get(credit_key, "")
            if raw is None or raw == "":
                credits = Decimal("0")
            elif isinstance(raw, Decimal):
                credits = raw
            elif isinstance(raw, (int, float)):
                credits = _parse_decimal_number(str(raw))
            else:
                credits = extract_credit_value(str(raw))
        else:
            credits = extract_credit_value(str(item))

        total += credits

    return total.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

