"""Leak checks for anything that leaves the maintainer's machine.

Used by scripts/build_knowledge_pack.py before it writes a pack and by
tests/test_knowledge_pack_privacy.py on the committed pack.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

# IIITD M.Tech roll numbers (MTyy###), generic IIITD roll numbers (2021123),
# pseudonymous ids produced by hash_student_id / older sanitize scripts, and
# Windows user paths.
LEAK_PATTERNS: dict[str, re.Pattern[str]] = {
    "mtech_roll_number": re.compile(r"\bMT\d{5}\b", re.IGNORECASE),
    "phd_roll_number": re.compile(r"\bPHD\d{5}\b", re.IGNORECASE),
    "pseudonymous_id": re.compile(r"\bStudent_[0-9A-F]{8,}\b", re.IGNORECASE),
    "sha256_hex": re.compile(r"\b[0-9a-f]{64}\b"),
    "email_address": re.compile(r"\b[\w.+-]+@iiitd\.ac\.in\b", re.IGNORECASE),
    "local_user_path": re.compile(r"[A-Za-z]:\\+Users\\+[^\\]+", re.IGNORECASE),
}

TEXT_SUFFIXES = {".csv", ".json", ".txt", ".md", ".jsonl"}


def scan_text(text: str, forbidden_terms: Iterable[str] = ()) -> list[str]:
    """Return human-readable findings (empty list means clean)."""
    findings = []
    for name, pattern in LEAK_PATTERNS.items():
        match = pattern.search(text)
        if match:
            findings.append(f"{name}: '{match.group(0)[:40]}'")
    lowered = text.lower()
    for term in forbidden_terms:
        term = (term or "").strip().lower()
        if len(term) >= 6 and term in lowered:
            findings.append(f"private term present: '{term[:3]}…' ({len(term)} chars)")
    return findings


def scan_directory(directory: Path, forbidden_terms: Iterable[str] = (),
                   exclude: Iterable[str] = ("manifest.json",)) -> dict[str, list[str]]:
    """Scan every text file under ``directory``; returns {relative_path: findings}.

    ``manifest.json`` is excluded by default: it only holds file checksums,
    which would otherwise match the 64-hex-character pattern.
    """
    terms = list(forbidden_terms)
    skipped = set(exclude)
    results: dict[str, list[str]] = {}
    for path in sorted(Path(directory).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES or path.name in skipped:
            continue
        findings = scan_text(path.read_text(encoding="utf-8", errors="ignore"), terms)
        if findings:
            results[str(path.relative_to(directory))] = findings
    return results
