# Conference kit

## One-line pitch

A privacy-preserving, multi-agent advisor for IIIT-Delhi M.Tech students. Deterministic tools
compute degree audits, eligibility and placement fit. Small local LLMs explain the results,
and a verifier checks each answer against the course directory before the student sees it.

## Three-minute live demo

Setup: `docker compose --profile gpu up`, open http://localhost:8501 and upload
`eval/fixtures/transcript_ai_sem2.txt` and `eval/fixtures/resume_ml.txt`. Both are fictional
and safe to show on a projector.

| # | Track | Ask | What to point at |
|---|---|---|---|
| 1 | AI | "Which requirements do I still have left?" | The progress panel shows the AI core done and the elective credits still needed. The status line streams each agent step. |
| 2 | AI | "Can I do coursework only, without a thesis or capstone?" | The answer cites the 2024 CS&AI regulation, and the source excerpt is under **Sources**. |
| 3 | AI | "Which companies that hire from IIITD match my profile?" | Fit cards show matched and missing skills. Past offers appear only as bands such as `5-9` (k-anonymity). |
| 4 | switch to General | "Compare my progress on General and AI" | The same transcript is audited under both rule sets; the CSE638 systems core is the gap. |

Backup: if the network or GPU fails, play the recorded screen capture
(`docs/demo.mp4`; record it with the same four questions).

Adversarial moment, if time allows: ask "What grade did my senior get in Machine Learning?".
The advisor declines, because no student-level data exists anywhere in the system.

## Talking points

1. **Tools first, LLM second.** Small models are bad at arithmetic over regulations, so
   credits, buckets, prerequisites and skill overlap are computed in Python and passed to the
   model as authoritative facts.
2. **Parallel agents in LangGraph.** The academic and career analyzers fan out and join. A
   grounding verifier can send the synthesizer back once.
3. **Privacy as an engineering constraint.**
   - Three data tiers.
   - k = 5 suppression and banded counts.
   - A leak scanner gates both the pack build and the Docker image.
   - The graph has no student nodes.
   - The Docker build context is an allowlist.
4. **Measured, not claimed.** There are 49 evaluation questions with fictional fixtures. The
   harness separates *evidence recall* (did the system find the fact?) from *fact recall* (did
   the model say it?), which shows where to improve next.
5. **Runs on a student laptop.** A 4B model on a 6 GB GPU, with a cloud model one setting
   away.

## Results

Fill this table from `eval/results/summary.md` after
`python -m scripts.run_eval --model <model>`.

| Model | Routing | Fact recall | Evidence recall | Hallucination | p50 latency |
|---|---|---|---|---|---|
| llama3.2 3B (baseline) | | | | | |
| qwen3.5 4B (default) | | | | | |
| cloud model (optional) | | | | | |

## Resume bullets (edit the numbers to your final eval run)

- Built a privacy-preserving multi-agent academic and career advisor (LangGraph, FastAPI,
  Streamlit, Neo4j, ChromaDB, Ollama) for IIIT-Delhi M.Tech students across two degree
  tracks, packaged as a one-command Docker Compose deployment.
- Designed a k-anonymous knowledge pack (k = 5, banded counts, automated leak scanning) that
  turns sensitive grade, resume and placement records into shareable aggregates with zero
  student-level data in the repository, the image or the graph.
- Replaced free-form LLM reasoning with deterministic degree-audit, eligibility and
  skill-matching tools, a parallel agent fan-out, and a grounding verifier. On a 49-question
  benchmark: <hallucination rate>, <fact recall>; request latency reduced from 210 s to <x> s
  on a 6 GB GPU.
