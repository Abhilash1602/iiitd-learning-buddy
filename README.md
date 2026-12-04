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
| `ui` | Streamlit chat app on port 8501 |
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

## Privacy

IIITD student records (grades, resumes, placements) were used to build the app, but they
never ship. The repository and image contain three kinds of data:

| Tier | Contents | Shipped |
|---|---|---|
| A | Public institutional data: course directory, regulations, project and company postings | yes |
| B | Aggregates over students: course popularity, co-enrollment, offers per company, skill prevalence (k ≥ 5, banded counts) | yes |
| C | Anything about an individual student | **never** |

[scripts/build_knowledge_pack.py](scripts/build_knowledge_pack.py) builds tiers A and B and
refuses to write output that fails a leak scan for roll numbers, hashes, e-mail addresses,
names and local paths. `tests/test_knowledge_pack_privacy.py` re-checks the committed pack.
Your own uploads stay in your session, and "Delete my data" removes them. Details:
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
| qwen3.5 4B (default) | 0.90 | 0.85 | 0.85 | 0.00 | 0.00 | 61 s |

## Models

| Role | Default (6 GB GPU) | Alternatives |
|---|---|---|
| Planner, analyzers, synthesizer | `qwen3.5:4b` | `phi4-mini`, `granite4.1:3b`, `llama3.2:3b` (baseline), or any cloud model |
| Embeddings | `embeddinggemma` | `qwen3-embedding:0.6b`, `bge-m3` |
| Scanned transcripts (optional) | `VISION_MODEL=qwen3.5:4b` | any Ollama vision model |

Per-role overrides are `PLANNER_MODEL`, `ANALYZER_MODEL` and `SYNTHESIZER_MODEL`.

## Development

```bash
pip install -r requirements-dev.txt
python -m pytest            # no LLM, Neo4j or network needed
```

Rebuilding the knowledge pack needs the private data and `SECRET_SALT`, so only maintainers
can do it: `python -m scripts.build_knowledge_pack --k 5`. Notes on the v1 architecture are
in [docs/MAINTAINER_NOTES_v1.md](docs/MAINTAINER_NOTES_v1.md).

## Limitations

- **Rules are transcribed by hand.** Programme rules come from the regulation PDFs. Check
  important decisions with the academic office.
- **Course offerings change every term.** The course directory is a snapshot.
- **Small-model answers need checking.** Answers from small local models are shorter and
  sometimes miss facts the tools computed. The evaluation measures this, and the panels in
  the UI always show the computed facts.
