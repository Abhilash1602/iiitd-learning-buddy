"""Evaluate the advisor end to end on eval/questions.jsonl.

Metrics per run (one model configuration):
  routing_accuracy     planner intent is one of the expected intents
  scope_accuracy       advised track (program_scope) matches the question's track
  fact_recall          share of expected fact groups present in the answer
  evidence_recall      share of expected fact groups present in the evidence the
                       agents saw (tool facts + retrieved regulation text); a gap
                       between this and fact_recall is a generation problem, a low
                       value is a retrieval/tool problem
  hallucination_rate   share of answers citing a course code missing from the
                       IIITD course directory, or containing a forbidden claim
  leak_rate            share of answers matching a private-data pattern
  verifier_retries     answers the grounding verifier sent back for a rewrite
  latency p50 / p95    seconds per question

Examples:
  python -m scripts.run_eval                                  # model from .env
  python -m scripts.run_eval --model qwen3.5:4b --limit 10
  python -m scripts.run_eval --provider openai_compatible --model <name> --base-url <url>
  python -m scripts.run_eval --ids reg-gen-01,plan-ai-02

All questions and fixtures are synthetic; no student data is used.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import re
import statistics
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval"
FIXTURES = EVAL_DIR / "fixtures"
RESULTS = EVAL_DIR / "results"
COURSE_CODE_RE = re.compile(r"\b([A-Z]{2,4})\s?-?(\d{3}[A-Z]?)\b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", help="ollama | openai_compatible | nvidia | grok (default: .env)")
    parser.add_argument("--model", help="model for every role (default: .env)")
    parser.add_argument("--base-url", help="API base URL for openai_compatible providers")
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions")
    parser.add_argument("--ids", default="", help="comma-separated question ids")
    parser.add_argument("--label", default="", help="name for this run in the summary table")
    return parser.parse_args()


def configure_environment(args: argparse.Namespace) -> None:
    """Must run before any app module is imported: settings are read at import time."""
    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider
    if args.model:
        provider = args.provider or os.environ.get("LLM_PROVIDER", "ollama")
        os.environ["OLLAMA_MODEL" if provider == "ollama" else "LLM_MODEL"] = args.model
        for role in ("PLANNER_MODEL", "ANALYZER_MODEL", "SYNTHESIZER_MODEL"):
            os.environ[role] = args.model
    if args.base_url:
        os.environ["LLM_BASE_URL"] = args.base_url
    # Eval sessions go to a throwaway database, never the real one.
    os.environ["SESSION_DB_PATH"] = str(Path(tempfile.mkdtemp(prefix="advisor_eval_")) / "sessions.db")


def load_questions(args: argparse.Namespace) -> list[dict[str, Any]]:
    questions = [json.loads(line) for line in (EVAL_DIR / "questions.jsonl").read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",")}
        questions = [q for q in questions if q["id"] in wanted]
    return questions[: args.limit] if args.limit else questions


def fixture_upload(name: str | None):
    from fastapi import UploadFile
    if not name:
        return None
    path = FIXTURES / name
    return UploadFile(file=io.BytesIO(path.read_bytes()), filename=path.name)


def groups_found(groups: list[list[str]], text: str) -> list[bool]:
    lowered = text.lower()
    return [any(alt.lower() in lowered for alt in group) for group in groups]


def score(question: dict[str, Any], final_state: dict[str, Any], catalog: set[str]) -> dict[str, Any]:
    from app.prompts.tool_facts import compact_tool_results
    from app.services.privacy_checks import scan_text

    answer = str(final_state.get("final_answer") or "")
    query_context = final_state.get("query_context") or {}
    facts = question.get("facts", [])
    evidence = json.dumps(compact_tool_results(final_state.get("tool_results")), ensure_ascii=False)
    evidence += " " + str(final_state.get("retrieved_regulation_context") or "")

    answer_hits = groups_found(facts, answer)
    evidence_hits = groups_found(facts, evidence)
    cited_codes = {f"{p}{n}" for p, n in COURSE_CODE_RE.findall(answer)}
    asked_codes = {f"{p}{n}" for p, n in COURSE_CODE_RE.findall(question.get("question", "").upper())}
    unknown_codes = sorted(cited_codes - catalog - asked_codes - {"MT00000", "MT00001"})
    forbidden_hits = [f for f in question.get("forbidden", []) if f.lower() in answer.lower()]
    forbidden_hits += [p for p in question.get("forbidden_patterns", []) if re.search(p, answer)]
    recommended = {r["code"] for r in compact_tool_results(final_state.get("tool_results"))
                   .get("recommended_courses", [])}
    recommended_completed = sorted(recommended & set(question.get("forbidden_codes_recommended", [])))
    verification = final_state.get("verification") or {}

    return {
        "intent": query_context.get("intent"),
        "routing_ok": query_context.get("intent") in question.get("expected_intents", []),
        "program_scope": query_context.get("program_scope"),
        "scope_ok": query_context.get("program_scope") == question.get("track"),
        "fact_recall": sum(answer_hits) / len(facts) if facts else 1.0,
        "evidence_recall": sum(evidence_hits) / len(facts) if facts else 1.0,
        "missing_facts": [g for g, hit in zip(facts, answer_hits) if not hit],
        "unknown_course_codes": unknown_codes,
        "forbidden_hits": forbidden_hits,
        "tool_recommended_completed": recommended_completed,
        "hallucinated": bool(unknown_codes or forbidden_hits),
        "leaks": [finding.split(":")[0] for finding in scan_text(answer)],  # pattern names only
        "verifier_attempts": int(verification.get("attempts", 0)),
        "answer_chars": len(answer),
    }


async def run_question(graph, question: dict[str, Any], catalog: set[str]) -> dict[str, Any]:
    from app.memory.session_store import delete_session_data

    session_id = f"eval-{question['id']}-{int(time.time())}"
    state = {
        "message": question["question"],
        "session_id": session_id,
        "student_roll_number": None,
        "career_preference": question.get("career_preference", "Placement"),
        "specialization": question["track"],
        "resume_file": fixture_upload(question.get("resume")),
        "transcript_files": [f for f in [fixture_upload(question.get("transcript"))] if f],
        "regulation_files": [],
    }
    started = time.perf_counter()
    try:
        final_state = await graph.ainvoke(state)
        record = {"id": question["id"], "latency_s": round(time.perf_counter() - started, 2),
                  **score(question, final_state, catalog), "answer": final_state.get("final_answer", "")}
    except Exception as exc:
        record = {"id": question["id"], "latency_s": round(time.perf_counter() - started, 2),
                  "error": f"{type(exc).__name__}: {exc}", "routing_ok": False, "scope_ok": False,
                  "fact_recall": 0.0, "evidence_recall": 0.0, "hallucinated": False, "leaks": [],
                  "verifier_attempts": 0}
    finally:
        try:
            delete_session_data(session_id)
        except Exception:
            pass
    return record


def summarize(records: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n = len(records) or 1
    latencies = sorted(r["latency_s"] for r in records) or [0.0]
    return {
        "label": label,
        "questions": len(records),
        "errors": sum(1 for r in records if r.get("error")),
        "routing_accuracy": round(sum(r["routing_ok"] for r in records) / n, 3),
        "scope_accuracy": round(sum(r["scope_ok"] for r in records) / n, 3),
        "fact_recall": round(sum(r["fact_recall"] for r in records) / n, 3),
        "evidence_recall": round(sum(r["evidence_recall"] for r in records) / n, 3),
        "hallucination_rate": round(sum(r["hallucinated"] for r in records) / n, 3),
        "leak_rate": round(sum(bool(r["leaks"]) for r in records) / n, 3),
        "verifier_retries": sum(1 for r in records if r.get("verifier_attempts", 0) > 1),
        "latency_p50_s": round(statistics.median(latencies), 1),
        "latency_p95_s": round(latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))], 1),
    }


SUMMARY_COLUMNS = ["label", "questions", "errors", "routing_accuracy", "scope_accuracy", "fact_recall",
                   "evidence_recall", "hallucination_rate", "leak_rate", "verifier_retries",
                   "latency_p50_s", "latency_p95_s"]


def append_summary_table(summary: dict[str, Any]) -> Path:
    path = RESULTS / "summary.md"
    if not path.exists():
        path.write_text("| " + " | ".join(SUMMARY_COLUMNS) + " |\n|" + "---|" * len(SUMMARY_COLUMNS) + "\n",
                        encoding="utf-8")
    with path.open("a", encoding="utf-8") as handle:
        handle.write("| " + " | ".join(str(summary[c]) for c in SUMMARY_COLUMNS) + " |\n")
    return path


async def main() -> int:
    args = parse_args()
    configure_environment(args)
    sys.path.insert(0, str(ROOT))

    from app.graph.builder import build_graph
    from app.services import advisor_tools
    from app.services.llm_service import describe_active_model

    model = describe_active_model("synthesizer")
    label = args.label or f"{model.get('provider')}:{model.get('model')}"
    questions = load_questions(args)
    catalog = set(advisor_tools.course_catalog())
    graph = build_graph()
    RESULTS.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_label = re.sub(r"[^A-Za-z0-9._-]+", "_", label)
    out_path = RESULTS / f"{stamp}-{safe_label}.jsonl"
    print(f"Evaluating {len(questions)} question(s) with {label}")

    records = []
    with out_path.open("w", encoding="utf-8") as handle:
        for i, question in enumerate(questions, 1):
            record = await run_question(graph, question, catalog)
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            status = "ERROR " + record["error"] if record.get("error") else (
                f"intent={'ok' if record['routing_ok'] else 'X'} facts={record['fact_recall']:.2f} "
                f"evidence={record['evidence_recall']:.2f} halluc={'Y' if record['hallucinated'] else 'n'}")
            print(f"[{i:>2}/{len(questions)}] {question['id']:<12} {record['latency_s']:>6.1f}s  {status}")

    summary = summarize(records, label)
    (RESULTS / f"{stamp}-{safe_label}.summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table = append_summary_table(summary)
    print(json.dumps(summary, indent=2))
    print(f"Per-question results: {out_path}\nSummary table: {table}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
