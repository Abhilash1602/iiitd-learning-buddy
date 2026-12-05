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

## Second demo (v3): profile → interview → trajectory → plan

Use the fictional `eval/fixtures/transcript_gen_sem1.txt` and `eval/fixtures/resume_ml.txt`,
plus the public 2024 CS&AI regulation PDF.

| # | Page | Do | What to point at |
|---|---|---|---|
| 1 | Profile | Upload the marksheet and the resume | The course table is editable. SGPA/CGPA are computed when the marksheet omits them (marked "estimated"). The resume highlights show "skills lean AI/ML". Completeness goes up. |
| 2 | Trajectory | Open the page | The decision agent has already inferred some answers ("We think: yes, 95% sure"). It asks only the questions it is unsure about. Answer one. |
| 3 | Trajectory | Click the branches | The Sem-2 CGPA ≥ 7.5 and < 7.5 scenarios show past placement rates with intervals. The AI / SDE / research goals sit under each. Click the AI leaf for Winter courses with past A-grade shares, or the research leaf for faculty whose public research areas match the resume. |
| 4 | Chat | Attach the regulation PDF: "Plan my remaining semesters for the AI specialisation" | The rules are extracted and quote-checked; review them on the Profile page. The plan follows the load rules. |
| 5 | Semester plan | Toggle **I will do TA duty**, then switch overload | TA takes 4 credits of load. Overload is offered only at CGPA ≥ 8, and the page says why. |

## Negative result slide: why the GNN was replaced

- **What we tried.** A GCN to predict placement from first-semester courses and grades. It
  produced 50/50 predictions.
- **Why it failed.**
  - There were only 55 placed-at-company edges, so the test split held about 5 positives.
  - Company nodes all carried the same constant feature.
  - Unplaced students were never modelled.
- **What the data supports.** About 140 students have CGPA, and placed / not placed is known
  for them. That supports placement rates by CGPA band, not per-student predictions.
- **What we ship instead.** A calibrated aggregate tree:
  - Jeffreys 80% intervals;
  - bands of at least 10 students;
  - rates rounded to 10%;
  - every cell below k = 5 suppressed.

  In one past batch, students with a recorded CGPA ≥ 7.5 were placed at about 80% (70–80%),
  and those below 7.5 at about 50% (40–60%). The CGPA is the one recorded before placements.
  These rates are lower bounds, because students who chose research or higher studies count
  as "not placed".
- **The lesson.** With small institutional data, honest uncertainty beats a model that
  cannot learn. The old code is in `experiments/gnn_placement/` with a write-up.

## Decision agent ("LLM-as-Jev")

Jev-style decision models answer narrow questions with a probability, not prose. We get the
same behaviour from a local open model:
- Qwen 3.5 4B answers with a single option letter.
- We read the top-20 next-token log-probabilities from Ollama and normalise over the option
  letters.

| Backend (30 labelled questions) | Accuracy | ECE | p50 latency |
|---|---|---|---|
| **Local logprobs (default)** | 0.93 | **0.05** | **2.4 s** |
| Local sampling, 5 votes | 0.93 | 0.09 | 12.2 s |

The probabilities are used in three places:
- to decide when to stop asking a student questions (confidence ≥ 0.6);
- to double-check each rule extracted from a regulation PDF; unconfirmed rules are flagged
  instead of applied;
- to switch to the hosted Jev API with one key, sending only derived fields.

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

| Model (6 GB RTX 3060) | Routing | Track | Fact recall | Evidence recall | Hallucination | Leaks | p50 latency |
|---|---|---|---|---|---|---|---|
| llama3.2 3B (baseline) | 0.92 | 1.00 | 0.64 | 0.83 | 0.00 | 0.00 | 86 s |
| qwen3.5 4B (v2) | 0.90 | 1.00 | 0.85 | 0.85 | 0.00 | 0.00 | 61 s |
| **qwen3.5 4B (default, v3)** | 0.94 | 1.00 | **0.88** | 0.89 | **0.00** | 0.00 | 68 s |

How the qwen3.5 row was produced:

- **5 reruns.** Five questions in the first qwen3.5 run hit Docker Desktop's memory limit
  (the Ollama runner was OOM-killed). They passed when rerun on a fresh container.
- **1 verifier fix.** The verifier used to flag a fake course code *the student asked about*.
  It now ignores codes that come from the question.

In the v3 run, three questions hit the same Ollama memory error and were rerun. A techtree refresh had made
`AI501`/`AI502` the primary codes for ML and Deep Learning. Cross-listed courses now show the code the
regulations use (CSE543, CSE641), and the four questions affected by this were rerun with the fix.
One of them (`reg-ai-08`) passes or fails from run to run, even though the right facts are always in the evidence; this is model variance.

Before the v2 changes, a transcript question took 210 s; the academic prompt overflowed the
8k context window.

## Resume bullets (numbers from eval/results/summary.md)

- Built a privacy-preserving multi-agent academic and career advisor (LangGraph, FastAPI,
  Streamlit, Neo4j, ChromaDB, Ollama) for IIIT-Delhi M.Tech students across two degree
  tracks, packaged as a one-command Docker Compose deployment.
- Designed a k-anonymous knowledge pack (k = 5, banded counts, automated leak scanning) that
  turns sensitive grade, resume and placement records into shareable aggregates with zero
  student-level data in the repository, the image or the graph.
- Replaced free-form LLM reasoning with deterministic degree-audit, eligibility and
  skill-matching tools, a parallel agent fan-out, and a grounding verifier. On a 49-question
  benchmark with a 4B local model: 85% fact recall, 0% hallucinated courses, 0 privacy leaks,
  and median latency cut from 210 s to 61 s on a 6 GB GPU.
- Replaced a non-learning placement GNN (50/50 on 55 edges) with a calibrated, k-anonymous
  career-trajectory tree (Bayesian intervals, suppressed small cells), shown as an interactive
  ECharts decision tree.
- Built a "LLM-as-Jev" decision agent that reads next-token probabilities from a local 4B
  model: 93% accuracy with a calibration error of 0.05 at 2.4 s per decision. It drives an
  adaptive student interview and verifies rules extracted from regulation PDFs.
- Added a load-aware semester planner that follows rules extracted from a student-supplied
  regulation PDF (overload only at CGPA ≥ 8, TA counts as 4 credits), keeping only rules
  whose quote is on the page.
