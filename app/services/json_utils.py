"""Robust extraction of JSON objects from LLM output.

Replaces the four copies of a greedy ``\\{.*\\}`` regex that used to live in the
graph nodes. Handles code fences, ``<think>`` blocks from reasoning models,
leading/trailing prose and several JSON objects in one reply.
"""

from __future__ import annotations

import json
import re
from typing import Any

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def strip_reasoning(text: str) -> str:
    """Remove ``<think>...</think>`` blocks emitted by reasoning models."""
    if not text:
        return ""
    cleaned = _THINK_RE.sub("", text)
    # An unterminated think block: drop everything up to the closing tag if any.
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned.strip()


def _candidates(text: str) -> list[str]:
    candidates = [text]
    candidates.extend(match.strip() for match in _FENCE_RE.findall(text))
    return candidates


def extract_json(text: str | None) -> dict[str, Any]:
    """Return the most complete JSON object found in ``text``, or ``{}``.

    Tries the whole string first, then fenced blocks, then decodes from every
    ``{`` position and keeps the largest object that parses.
    """
    if not text:
        return {}
    text = strip_reasoning(str(text))

    for candidate in _candidates(text):
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(value, dict):
            return value

    decoder = json.JSONDecoder()
    best: dict[str, Any] = {}
    best_span = 0
    for match in re.finditer(r"\{", text):
        start = match.start()
        try:
            value, end = decoder.raw_decode(text, start)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(value, dict) and (end - start) > best_span:
            best, best_span = value, end - start
    return best
