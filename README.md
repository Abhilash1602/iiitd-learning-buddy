# IIIT-Delhi M.Tech Pathway Advisor

A local-first, multi-agent academic and career advisor for **M.Tech CSE (General)** and
**M.Tech CSE (AI Specialization)** students at IIIT-Delhi. You ask it things like *"Which
requirements do I still have left?"*, *"Thesis or capstone for an industry job?"* or *"Which
companies that hire from IIITD match my resume?"*. Its answers are grounded in the official
regulations, the course directory and anonymised placement statistics, plus your own
transcript and resume.

- **Deterministic where it matters.** Degree audits, prerequisite checks, course
  recommendations and company/project matching are computed in code. The LLM explains the
  results; it does not invent them.
- **Verified answers.** Every course code in an answer is checked against the IIITD course
  directory. If the answer contains an unknown course, the model is asked to rewrite it once;
  if the rewrite still fails, the answer is flagged.
- **Private by design.** The app ships a k-anonymous *knowledge pack*. No student-level
  record is in this repository, the Docker image or the graph database (see
  [docs/PRIVACY.md](docs/PRIVACY.md)).
- **Runs on a laptop.** The default model is a 4B open model on a 6 GB GPU through Ollama.
  A cloud model is one setting away.

**New in v3:**
- **Profile.** A local, editable student profile built from your marksheet (including scans),
  resume and next term's timetable.
- **Career-trajectory tree.** A collapsible tree of Sem-2 CGPA scenarios → AI / SDE / research
  → courses, skill gaps and labs, with historical rates and uncertainty from past batches.
- **Yes/no decision agent.** An "LLM-as-Jev" agent reads Qwen's answer-token probabilities.
  It asks only what it cannot infer confidently.
- **Regulation PDFs in chat.** Drop in your batch's M.Tech regulation PDF to extract its rules.
  A **semester planner** then takes you to the 4th semester within the load rules (overload only
  at CGPA ≥ 8; TA duty counts as 4 credits).

---

## Quick start (Docker)

Requirements: [Docker Desktop](https://www.docker.com/products/docker-desktop/), about 10 GB
free disk space, and optionally an NVIDIA GPU (on Windows this needs WSL2 and the NVIDIA
Container Toolkit).

```bash
git clone <this repo> && cd iiitd_learning_pathway_tracker
cp .env.example .env               # set NEO4J_PASSWORD; everything else has defaults
docker compose --profile gpu up    # or: docker compose --profile cpu up
```

Open **http://localhost:8501**. The first start downloads the models (a few GB). Follow it
with `docker compose logs -f init`.

| Service | What it does |
|---|---|
| `ui` | Streamlit app on port 8501: Chat, Profile, Trajectory and Semester plan pages |
| `backend` | FastAPI and the LangGraph agents (port 8000, local only) |
| `ollama-gpu` / `ollama-cpu` | Local LLM and embedding models |
| `neo4j` | Course, prerequisite, project, company and skill graph (no student nodes) |
| `init` | One-shot job: pulls models, loads the knowledge pack into Neo4j, indexes regulations into Chroma |

**Using a cloud model instead:** set these in `.env`:

```
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=...
LLM_API_KEY=...
LLM_MODEL=...
```

Any OpenAI-compatible endpoint works (Groq, NVIDIA NIM, OpenRouter, vLLM and others). Keep
the `cpu` profile for the small embedding model.

## Quick start (without Docker)

```bash
python -m venv venv && venv/Scripts/activate        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3.5:4b && ollama pull embeddinggemma
cp .env.example .env                                 # NEO4J_ENABLED=false works without Neo4j
python -m scripts.init_services --skip-models        # index regulations (and the graph if Neo4j is on)
uvicorn app.routes.main:app --port 8000              # terminal 1
streamlit run app/main.py                            # terminal 2
```

---

## How it works

```mermaid
flowchart LR
    U[Student: question + optional transcript/resume] --> I[Ingest and session memory]
    I --> UP[Parse uploads<br/>text layer, then OCR, then vision model]
    UP --> P[Query planner<br/>intent, track, flags]
    P --> C[Load context<br/>knowledge pack, Neo4j]
    C --> T[Advisor tools<br/>degree audit, eligibility,<br/>recommendations, matching]
    T --> R{Needs<br/>regulations?}
    R -- yes --> RR[Regulation RAG<br/>Chroma, keyword fallback]
    R -- no --> F
    RR --> F((fan-out))
    F --> A[Academic analyzer]
    F --> K[Career analyzer]
    A --> J((join))
    K --> J
    J --> PP[Pathway planner<br/>graph of courses and milestones]
    J --> S
    PP --> S[Synthesizer]
    S --> V{Verifier<br/>course codes exist?}
    V -- no, retry once --> S
    V -- yes --> O[Answer, panels, citations]
```

- **Orchestration.** LangGraph `StateGraph` in [app/graph/builder.py](app/graph/builder.py).
  The two analyzers run in parallel, and a reducer merges their traces.
- **Tools.** [app/services/advisor_tools.py](app/services/advisor_tools.py), with the
  programme rules in [app/services/program_rules.py](app/services/program_rules.py),
  transcribed from the 2025 M.Tech CSE and 2024 CS&AI regulations.
- **LLM layer.** [app/services/llm_service.py](app/services/llm_service.py) uses Ollama
  JSON/schema mode or any OpenAI-compatible API, with a model per role and validated JSON
  with retry.
- **API** ([app/routes/chat.py](app/routes/chat.py)):

  | Endpoint | Purpose |
  |---|---|
  | `POST /chat/stream` | Server-sent events: one event per agent step, then the verified answer |
  | `POST /chat/query` | Answer in a single JSON response |
  | `GET /chat/session/{id}/history` | Earlier turns of a conversation |
  | `DELETE /chat/session/{id}` | Delete a session's data ("delete my data") |
  | `/courses?q=` | Course search |
  | `/health` | Service status |

### Profile, trajectory and decision agent (v3)

```mermaid
flowchart LR
    D[Marksheet, resume,<br/>timetable, regulation PDF] --> X[Extraction<br/>text, OCR, vision model]
    X --> PR[(Local profile<br/>SQLite, editable)]
    PR --> Q[Interview<br/>decision agent infers<br/>or asks yes/no]
    Q --> PR
    PR --> TT[Trajectory tree<br/>CGPA scenario → goal →<br/>courses, skill gaps, labs]
    PR --> SP[Semester planner<br/>to the 4th semester,<br/>load + overload + TA rules]
    RS[trajectory_stats.json<br/>k ≥ 5 aggregates] --> TT
    FR[faculty_research.csv<br/>public profiles] --> TT
    RX[Regulation extractor<br/>quote-checked rules,<br/>verified by decision agent] --> PR
```

- **Profile.** [app/memory/profile_store.py](app/memory/profile_store.py) and
  [app/services/profile_service.py](app/services/profile_service.py).
  - It lives in the same local SQLite file as the sessions and has no expiry.
  - "Delete my profile" removes it.
  - SGPA/CGPA are computed from grade points × credits when the marksheet does not print
    them, and are marked as estimates.
- **Decision agent.** [app/services/decision_service.py](app/services/decision_service.py)
  answers narrow yes/no or multiple-choice questions with a probability.
  - It asks Ollama for a single option letter with `logprobs` and normalises over the
    option tokens.
  - Without logprobs, it falls back to schema-constrained voting.
  - An optional hosted Jev backend is used only when `JEV_API_KEY` is set.
  - It drives the interview ([app/services/interview.py](app/services/interview.py)) and
    double-checks each rule extracted from a regulation PDF.
- **Trajectory.** [app/services/trajectory.py](app/services/trajectory.py) builds the tree from
  `trajectory_stats.json` (in `knowledge_pack/private/`; a public clone uses the synthetic sample).
  - That file holds placement rates by CGPA band (Jeffreys 80% intervals, bands of at least
    10 students, rates rounded to 10%) and the role mix among placed students.
  - Personal fit (courses, postings, labs) is shown beside the statistics, never mixed into
    them.
  - This replaces the earlier GNN, which predicted 50/50 on 55 placement edges (see
    [experiments/gnn_placement/](experiments/gnn_placement/)).
- **Regulations and planner.**
  - [app/services/regulation_extractor.py](app/services/regulation_extractor.py) keeps a
    rule only if its quote is on the page and contains the number. The student accepts
    rules on the Profile page.
  - [app/services/semester_planner.py](app/services/semester_planner.py) plans the
    remaining semesters under those rules.

| Endpoint | Purpose |
|---|---|
| `POST /profile`, `GET/PUT/DELETE /profile/{id}` | Create, read, edit and delete the local profile |
| `POST /profile/{id}/upload` | `kind` = marksheet, resume or timetable; extraction only, returns editable fields |
| `GET /profile/{id}/completeness` | Score plus "add X to sharpen Y" suggestions |
| `GET /profile/{id}/interview/next`, `POST .../answer` | Next yes/no question (or what was inferred) |
| `GET /profile/{id}/trajectory` | The career-trajectory tree |
| `POST /profile/{id}/regulation`, `PUT /profile/{id}/rules` | Extract rules from a regulation PDF; accept them |
| `POST /profile/{id}/plan` | Plan to the 4th semester (option, TA, overload, grade-friendly electives) |

## Privacy

IIITD student records (grades, resumes, placements) were used to build the app, but they
never ship. The repository and image contain three kinds of data:

| Tier | Contents | In this repository |
|---|---|---|
| A (public) | Course directory (refreshed from the IIITD techtree), regulations, faculty research areas from public profile pages | yes |
| A (institutional) | Project postings, company postings, course grade distributions | **no**: synthetic samples |
| B | Aggregates over students: course popularity, co-enrollment, offers per company, skill prevalence, placement rate and role mix by CGPA band (k ≥ 5, banded counts, rounded rates) | **no**: synthetic samples |
| C | Anything about an individual student | **never** |

**A clone runs on synthetic data.** The placement, grade, company and project statistics in
`knowledge_pack/sample/` are invented (same columns, fictional values), and the sidebar says so.
The real files are built by the maintainer into the gitignored `knowledge_pack/private/`.

[scripts/build_knowledge_pack.py](scripts/build_knowledge_pack.py) builds tiers A and B and
refuses to write output that fails a leak scan for roll numbers, hashes, e-mail addresses,
names and local paths. `tests/test_knowledge_pack_privacy.py` re-checks the committed pack.
Your own uploads stay in your session, and "Delete my data" removes them. Your profile stays
in the local database on your machine until you delete it. Details:
[docs/PRIVACY.md](docs/PRIVACY.md).

## Evaluation

`eval/questions.jsonl` holds 49 questions across both tracks: regulations, course facts,
transcript-based planning, career and project matching, and adversarial prompts such as
non-existent courses and requests for another student's grades. The transcripts and resumes
in `eval/fixtures/` are fictional.

```bash
python -m scripts.run_eval --model qwen3.5:4b
python -m scripts.run_eval --provider openai_compatible --model <name> --base-url <url>
```

| Metric | Meaning |
|---|---|
| routing accuracy | the planner picked an acceptable intent |
| fact recall | the expected facts appear in the answer |
| evidence recall | the expected facts were in the evidence the agents saw; a gap between this and fact recall points to generation, not retrieval |
| hallucination rate | the answer cites a course not in the directory, or makes a forbidden claim |
| leak rate | the answer matches a private-data pattern |

Results are appended to `eval/results/summary.md`. Latest results on an RTX 3060 (6 GB):

| Model | Routing | Fact recall | Evidence recall | Hallucination | Leaks | p50 latency |
|---|---|---|---|---|---|---|
| llama3.2 3B | 0.92 | 0.64 | 0.83 | 0.00 | 0.00 | 86 s |
| qwen3.5 4B (v2) | 0.90 | 0.85 | 0.85 | 0.00 | 0.00 | 61 s |
| qwen3.5 4B (default, v3) | 0.94 | 0.88 | 0.89 | 0.00 | 0.00 | 68 s |

**Decision agent.** `eval/decisions.jsonl` holds 30 labelled yes/no and multiple-choice
questions: 13 about student profiles and 17 about regulation excerpts.

```bash
python -m scripts.run_decision_eval --backends local_logprobs,local_sampling
```

| Backend (qwen3.5 4B) | Accuracy | Calibration error (ECE) | p50 latency |
|---|---|---|---|
| local_logprobs (default) | 0.93 | 0.05 | 2.4 s |
| local_sampling (5 votes) | 0.93 | 0.09 | 12.2 s |

## Models

| Role | Default (6 GB GPU) | Alternatives |
|---|---|---|
| Planner, analyzers, synthesizer | `qwen3.5:4b` | `phi4-mini`, `granite4.1:3b`, `llama3.2:3b` (baseline), or any cloud model |
| Embeddings | `embeddinggemma` | `qwen3-embedding:0.6b`, `bge-m3` |
| Scanned transcripts (optional) | `VISION_MODEL=qwen3.5:4b` | any Ollama vision model |

Per-role overrides are `PLANNER_MODEL`, `ANALYZER_MODEL` and `SYNTHESIZER_MODEL`.

The decision agent uses `DECISION_BACKEND`:
- `auto` (the default) uses local logprobs, or the hosted Jev API when `JEV_API_KEY` is set.
- `local_sampling` uses schema-constrained voting.
- `jev` uses the hosted Jev API, with `JEV_API_KEY` and optionally `JEV_DECISIONS_URL` and
  `JEV_MODEL`.

`DECISION_CONFIDENCE_THRESHOLD` (0.6) sets how sure the agent must be before it stops asking.

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest            # no LLM, Neo4j or network needed
```

Rebuilding the knowledge pack needs the private data and `SECRET_SALT`, so only maintainers
can do it: `python -m scripts.build_knowledge_pack --k 5`. It writes the institutional files
to `knowledge_pack/private/` (gitignored). `python -m scripts.make_sample_pack` regenerates the
synthetic samples. Do not push an image built on a maintainer's machine: it contains `private/`. Notes on the v1 architecture are
in [docs/MAINTAINER_NOTES_v1.md](docs/MAINTAINER_NOTES_v1.md).

Anyone can refresh the public data each semester:

```bash
python -m scripts.refresh_public_data             # techtree courses + faculty research areas
python -m scripts.refresh_public_data --dry-run   # report changes, write nothing
```

What the refresh does:
- **Robots and pacing.** It honours `robots.txt` and waits a second between requests.
- **What it keeps.** No e-mail addresses or photos are kept.
- **Leak scan.** The pack's leak scan runs on the result before anything is written.
- **Where it writes.** Snapshots go to `data/public/` and are merged into `knowledge_pack/`.
  Pack rebuilds keep them.

## Limitations

- **Built-in rules are transcribed by hand.** Programme rules come from the 2024/2025
  regulation PDFs. Rules extracted from a newer PDF are quote-checked but must be accepted by
  the student. The load limits (16 normal / 20 overload credits) are advisor defaults until a
  PDF states them. Check important decisions with the academic office.
- **Course offerings change every term.** Refresh the course directory from the techtree,
  or upload the timetable so recommendations only use courses that are actually offered.
- **The trajectory is history, not a forecast.** The rates describe one past batch (about 140
  students). Role labels are known for only some placements, and course-level effects are
  mostly too small to estimate.
- **Small-model answers need checking.** Answers from small local models are shorter and
  sometimes miss facts the tools computed. The evaluation measures this, and the panels in
  the UI always show the computed facts.

## License. 
The code is released under the MIT License (see LICENSE). The regulation documents, course directory and faculty information are IIIT-Delhi's published material, included for reference; this license does not cover them.
