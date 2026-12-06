"""Extract programme rules from a regulation PDF the student uploads.

Regulations change between batches, so the advisor must follow the document the student
gives it, not only the rules it ships with. Extraction is defensive:

1. The LLM reads the PDF page by page and proposes rules from a fixed vocabulary, each with
   the exact sentence it came from.
2. A proposal is kept only if its quote really occurs on that page and its number occurs in
   the quote (no invented values).
3. The decision agent then answers "Does this excerpt state that <rule> is <value>?"; rules
   it does not confirm are flagged for the student instead of being applied silently.
4. The result is diffed against the built-in rules; the student accepts it on the Profile page.
"""

from __future__ import annotations

import io
import re
from typing import Any

from app.services import advisor_tools, decision_service
from app.services.llm_service import LLMError, call_llm_json
from app.services.program_rules import LOAD_RULES, get_program_rules

# key -> (description used in prompts and verification, unit, value type)
RULE_VOCABULARY: dict[str, tuple[str, str, type]] = {
    "total_credits": ("total credits required to graduate", "credits", int),
    "normal_max_credits": ("maximum credits a student may register for in a regular semester", "credits", int),
    "overload_max_credits": ("maximum credits allowed when overloading in a semester", "credits", int),
    "overload_min_cgpa": ("minimum CGPA needed to be allowed to overload (register extra credits)", "CGPA", float),
    "ta_credits": ("credits that teaching-assistant (TA) duty counts for in a semester", "credits", int),
    "min_cgpa_graduate": ("minimum CGPA required to graduate", "CGPA", float),
    "thesis_coursework_credits": ("coursework credits required in the thesis option", "credits", int),
    "thesis_credits": ("thesis credits in the thesis option", "credits", int),
    "capstone_credits": ("capstone project credits in the capstone/non-thesis option", "credits", int),
    "max_ip_is_credits": ("maximum combined credits of independent project and independent study", "credits", int),
    "max_online_credits": ("maximum credits from online courses", "credits", int),
    "max_open_elective_credits": ("maximum open-elective credits", "credits", int),
    "core_credits": ("credits of core courses required for the specialisation", "credits", int),
}

# Keys that map onto the planner's load rules / the built-in programme rules for diffing.
LOAD_KEYS = {"normal_max_credits", "overload_max_credits", "overload_min_cgpa", "ta_credits"}

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "rules": {"type": "array", "items": {"type": "object", "properties": {
            "key": {"type": "string", "enum": list(RULE_VOCABULARY)},
            "value": {"type": "number"},
            "specialisation": {"type": "string"},
            "quote": {"type": "string"},
        }, "required": ["key", "value", "quote"]}},
        "buckets": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"},
            "min_credits": {"type": "number"},
            "courses": {"type": "array", "items": {"type": "string"}},
            "quote": {"type": "string"},
        }, "required": ["name", "min_credits", "quote"]}},
    },
    "required": ["rules", "buckets"],
}


def _pages(file_bytes: bytes, filename: str) -> list[str]:
    if filename.lower().endswith(".pdf"):
        try:
            import fitz

            with fitz.open(stream=file_bytes, filetype="pdf") as doc:
                pages = [page.get_text("text") for page in doc]
        except Exception:
            from pypdf import PdfReader

            pages = [(p.extract_text() or "") for p in PdfReader(io.BytesIO(file_bytes)).pages]
        if sum(len(p.strip()) for p in pages) < 200:  # scanned PDF
            from app.services.document_extractor import extract_pdf_text_with_ocr

            pages = [extract_pdf_text_with_ocr(file_bytes)]
        return pages
    text = file_bytes.decode("utf-8", errors="ignore")
    return [part for part in re.split(r"\f|\n-{3,}\s*page\s*\d+\s*-{3,}\n", text, flags=re.I) if part.strip()]


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9.]+", " ", (text or "").lower()).strip()


def _number_in(value: float, text: str) -> bool:
    numbers = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text or "")}
    return float(value) in numbers


def _prompt(page_text: str) -> str:
    vocabulary = "\n".join(f"- {k}: {d} ({u})" for k, (d, u, _) in RULE_VOCABULARY.items())
    return f"""Read this page of an M.Tech regulation and extract only rules it states explicitly.

Rule keys you may use:
{vocabulary}

Also list requirement buckets (e.g. "Core AI courses: 12 credits from Artificial Intelligence, Machine Learning ...")
with their minimum credits and the course names listed.

Rules:
1. "quote" must be copied exactly from the page (one sentence or bullet).
2. The number in "value" must appear in the quote. If the page does not state a rule, do not include it.
3. "specialisation" is the programme or specialisation the rule applies to, or "" if general.
Return JSON: {{"rules": [...], "buckets": [...]}}.

Page:
{page_text[:6000]}"""


def _match_courses(names: list[str]) -> list[str]:
    """Map course names or codes listed in a bucket to course-directory codes."""
    catalog = advisor_tools.course_catalog()
    by_name: dict[str, str] = {}
    for code, course in catalog.items():
        if code == course["course_code"]:
            by_name[_squash(course["course_name"])] = code
            if course["acronym"]:
                by_name[_squash(course["acronym"])] = code
    codes = []
    parts = [part for name in names or [] for part in re.split(r"\s+or\s+|/|,|;|\(", str(name))]
    for name in parts:
        name = name.strip(" )-.")
        if len(name) < 2:
            continue
        found = advisor_tools.expand_course_codes(name)
        code = (catalog.get(found[0]) or {}).get("course_code") if found else by_name.get(_squash(name))
        if code and code not in codes:
            codes.append(code)
    return codes


def verify_rule(rule: dict[str, Any], backend: str | None = None) -> dict[str, Any]:
    description, unit, _ = RULE_VOCABULARY[rule["key"]]
    decision = decision_service.decide(
        f"Does this excerpt state that the {description} is {rule['value']:g} {unit}?",
        ["yes", "no"], context=rule["quote"], backend=backend)
    return {"p_yes": decision.probabilities.get("yes"), "confidence": decision.confidence,
            "backend": decision.backend, "confirmed": decision.choice == "yes"
            and decision.confidence >= decision_service.settings.DECISION_CONFIDENCE_THRESHOLD}


def extract_program_rules(file_bytes: bytes, filename: str, *, verify: bool = True,
                          scope: str = "") -> dict[str, Any]:
    pages = _pages(file_bytes, filename)
    rules: dict[str, dict[str, Any]] = {}
    buckets: list[dict[str, Any]] = []
    rejected = 0
    for page_no, page in enumerate(pages, start=1):
        if len(page.strip()) < 80:
            continue
        try:
            proposal = call_llm_json(_prompt(page), "You extract rules from academic regulations as JSON.",
                                     role="analyzer", schema=EXTRACTION_SCHEMA)
        except LLMError:
            continue
        squashed_page = _squash(page)
        for item in proposal.get("rules") or []:
            key, quote = item.get("key"), str(item.get("quote") or "")
            try:
                value = float(item.get("value"))
            except (TypeError, ValueError):
                rejected += 1
                continue
            if key not in RULE_VOCABULARY or _squash(quote) not in squashed_page or not _number_in(value, quote):
                rejected += 1
                continue
            cast = RULE_VOCABULARY[key][2]
            rule = {"key": key, "value": cast(value), "quote": quote.strip(), "page": page_no,
                    "specialisation": str(item.get("specialisation") or "").strip(), "status": "found"}
            rules.setdefault(key, rule)  # first statement wins; later duplicates are usually restatements
        for item in proposal.get("buckets") or []:
            quote = str(item.get("quote") or "")
            try:
                min_credits = int(float(item.get("min_credits")))
            except (TypeError, ValueError):
                continue
            if _squash(quote) not in squashed_page or not _number_in(min_credits, quote):
                rejected += 1
                continue
            buckets.append({"name": str(item.get("name") or "").strip(), "min_credits": min_credits,
                            "course_codes": _match_courses(item.get("courses") or []),
                            "courses_listed": item.get("courses") or [], "quote": quote.strip(), "page": page_no})

    for key in RULE_VOCABULARY:
        rules.setdefault(key, {"key": key, "value": None, "status": "not_found"})
    if verify:
        for rule in rules.values():
            if rule["status"] == "found":
                rule["verification"] = verify_rule(rule)
                if not rule["verification"]["confirmed"]:
                    rule["status"] = "unconfirmed"

    return {
        "source": filename,
        "pages": len(pages),
        "rules": rules,
        "buckets": dedupe_buckets(buckets),
        "rejected_proposals": rejected,
        "diff": diff_against_builtin(rules, scope),
    }


def dedupe_buckets(buckets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per bucket name (keeps the version with the most matched courses)."""
    best: dict[str, dict[str, Any]] = {}
    for bucket in buckets:
        key = re.sub(r"s$", "", _squash(bucket["name"]))
        current = best.get(key)
        if current is None or len(bucket["course_codes"]) > len(current["course_codes"]):
            best[key] = bucket
    return list(best.values())


def diff_against_builtin(rules: dict[str, dict[str, Any]], scope: str = "") -> list[dict[str, Any]]:
    builtin = get_program_rules(scope or "CSE_GEN")
    baseline: dict[str, Any] = {k: LOAD_RULES[k] for k in LOAD_KEYS}
    baseline["total_credits"] = builtin["total_credits"]
    thesis = builtin["completion_options"].get("thesis") or {}
    baseline["thesis_coursework_credits"] = thesis.get("coursework")
    baseline["thesis_credits"] = thesis.get("project_credits")
    caps = {c["code"]: c["max_credits"] for c in builtin["caps"]}
    baseline["max_ip_is_credits"] = caps.get("IP_IS")
    baseline["max_online_credits"] = caps.get("ONLINE")
    baseline["max_open_elective_credits"] = caps.get("OPEN_ELECTIVE")
    out = []
    for key, rule in rules.items():
        old = baseline.get(key)
        new = rule.get("value")
        if rule["status"] == "not_found":
            change = "not_found"
        elif old is None:
            change = "new"
        else:
            change = "same" if float(old) == float(new) else "changed"
        out.append({"key": key, "description": RULE_VOCABULARY[key][0], "builtin": old, "extracted": new,
                    "change": change, "status": rule["status"], "page": rule.get("page"),
                    "quote": rule.get("quote", "")})
    order = {"changed": 0, "new": 1, "same": 2, "not_found": 3}
    return sorted(out, key=lambda d: (order[d["change"]], d["key"]))


def accepted_overrides(extraction: dict[str, Any], accepted_keys: list[str] | None = None,
                       include_buckets: bool = False) -> dict[str, Any]:
    """The subset of extracted rules a student accepted, in the shape the planner and audit use.

    Requirement buckets replace the built-in ones only when the student opts in: course lists
    read from prose are often incomplete, and a partial bucket would distort the degree audit.
    """
    keys = set(accepted_keys or [k for k, r in extraction["rules"].items() if r["status"] == "found"])
    load = {k: r["value"] for k, r in extraction["rules"].items() if k in keys and k in LOAD_KEYS
            and r.get("value") is not None}
    if load:
        load["verified"] = True
        load["source"] = f"From your regulation PDF: {extraction['source']}"
    program = {k: r["value"] for k, r in extraction["rules"].items()
               if k in keys and k not in LOAD_KEYS and r.get("value") is not None}
    return {"source": extraction["source"], "load": load, "program": program,
            "buckets": [b for b in extraction.get("buckets") or [] if b.get("course_codes")] if include_buckets else []}
