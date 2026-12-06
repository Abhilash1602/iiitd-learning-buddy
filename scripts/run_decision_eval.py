"""Evaluate the decision agent (LLM-as-Jev) on eval/decisions.jsonl.

    python -m scripts.run_decision_eval --model qwen3.5:4b
    python -m scripts.run_decision_eval --backends local_logprobs,local_sampling,jev

Reports per backend: accuracy, expected calibration error (ECE, 5 bins over the chosen
option's probability), mean confidence, and latency. Appends a row to
eval/results/decisions_summary.md.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "eval" / "decisions.jsonl"
RESULTS = ROOT / "eval" / "results"


def expected_calibration_error(records: list[dict], bins: int = 5) -> float:
    total = len(records)
    if not total:
        return 0.0
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        group = [r for r in records if lo < r["p_choice"] <= hi or (b == 0 and r["p_choice"] == 0)]
        if group:
            accuracy = sum(r["correct"] for r in group) / len(group)
            confidence = sum(r["p_choice"] for r in group) / len(group)
            ece += len(group) / total * abs(accuracy - confidence)
    return round(ece, 3)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="local model (default: .env)")
    parser.add_argument("--backends", default="local_logprobs,local_sampling",
                        help="comma-separated: local_logprobs, local_sampling, jev")
    parser.add_argument("--samples", type=int, default=5, help="samples for local_sampling")
    args = parser.parse_args()
    if args.model:
        os.environ["OLLAMA_MODEL"] = os.environ["DECISION_MODEL"] = args.model
    sys.path.insert(0, str(ROOT))

    from app.core.config import settings
    from app.services import decision_service

    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for backend in [b.strip() for b in args.backends.split(",") if b.strip()]:
        if backend == "jev" and not settings.JEV_API_KEY:
            print("skipping jev: JEV_API_KEY not set")
            continue
        decision_service.decide("warm-up?", ["yes", "no"], "warm-up", backend=backend)  # load the model
        records = []
        for q in questions:
            started = time.perf_counter()
            d = decision_service.decide(q["question"], q["options"], q["context"], backend=backend,
                                        samples=args.samples)
            records.append({"id": q["id"], "category": q["category"], "expected": q["expected"], "choice": d.choice,
                            "correct": d.choice == q["expected"], "p_choice": d.probabilities[d.choice],
                            "probabilities": d.probabilities, "backend": d.backend, "error": d.error,
                            "latency_ms": int((time.perf_counter() - started) * 1000)})
            print(f"{backend:<15} {q['id']:<12} {'ok ' if records[-1]['correct'] else 'X  '} "
                  f"p={records[-1]['p_choice']:.2f} {records[-1]['latency_ms']:>6} ms {d.error}")
        latencies = [r["latency_ms"] for r in records]
        row = {
            "backend": backend,
            "model": settings.DECISION_MODEL or settings.OLLAMA_MODEL if backend != "jev" else settings.JEV_MODEL,
            "questions": len(records),
            "accuracy": round(sum(r["correct"] for r in records) / len(records), 3),
            "accuracy_profile": round(statistics.mean(r["correct"] for r in records if r["category"] == "profile"), 3),
            "accuracy_regulation": round(statistics.mean(r["correct"] for r in records if r["category"] == "regulation"), 3),
            "ece": expected_calibration_error(records),
            "mean_p_choice": round(statistics.mean(r["p_choice"] for r in records), 3),
            "latency_p50_ms": int(statistics.median(latencies)),
            "errors": sum(bool(r["error"]) for r in records),
        }
        rows.append(row)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        (RESULTS / f"{stamp}-decisions-{backend}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    table = RESULTS / "decisions_summary.md"
    columns = ["backend", "model", "questions", "accuracy", "accuracy_profile", "accuracy_regulation", "ece",
               "mean_p_choice", "latency_p50_ms", "errors"]
    if not table.exists():
        table.write_text("| " + " | ".join(columns) + " |\n|" + "---|" * len(columns) + "\n", encoding="utf-8")
    with table.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write("| " + " | ".join(str(row[c]) for c in columns) + " |\n")
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
