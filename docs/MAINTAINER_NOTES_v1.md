# Maintainer notes (v1 architecture; kept for reference — see the top-level README for v2)

This repository is now a local end-to-end academic and career advising system for IIIT-Delhi M.Tech students.

It combines:

- a FastAPI backend agent graph,
- a Streamlit frontend,
- Neo4j for structured knowledge graph retrieval,
- ChromaDB for regulation chunk retrieval,
- SQLite for session memory,
- local CSV/JSON datasets under `data/`,
- optional OCR/VLM-based document extraction for uploads and offline data preparation.

The backend is not just a simple chatbot. It plans the query, loads only relevant context, retrieves regulation evidence when needed, runs academic and career analysis, optionally builds a pathway graph, and finally synthesizes a grounded answer.

## 1. Current Architecture

### Runtime services

- Backend API: `app/routes/main.py`
- Main chat endpoint: `POST /chat/query` in `app/routes/chat.py`
- Frontend: `app/main.py`
- Agent graph builder: `app/graph/builder.py`
- Query planning and routing: `app/graph/nodes/query_planner.py`
- Academic/career/pathway/final synthesis nodes: `app/graph/nodes/agents_nodes.py`
- Upload processing, session memory, context loading, regulation retrieval: `app/graph/nodes/system_nodes.py`
- Neo4j access layer: `app/services/neo4j_service.py`
- Regulation vector store: `app/services/chromadb_store.py`
- Regulation retrieval and JSON-corpus fallback: `app/services/document_retriever.py`
- Session memory store: `app/memory/session_store.py`

### Persistent local stores

- Neo4j graph data: `neo4j_data/`
- ChromaDB persistence: `chroma_db/`
- Session memory SQLite DB: `data/memory/session_memory.db`
- Processed regulation corpus JSON: `data/processed/regulation_chunk_corpus.json`

### Data roots used by the current code

- Raw source inputs: `data/raw/`
- Processed tabular / JSON intermediates: `data/processed/`
- Sanitized graph-ingestion CSVs: `data/sanitized/`

## 2. What A Fresh Clone Needs

If someone clones this repo and also has the `data/` folder, the shortest path to a working local system is:

1. Create and activate a Python virtual environment.
2. Install Python dependencies.
3. Start local Neo4j with Docker.
4. Configure `.env` for Neo4j and the LLM provider.
5. Ingest the graph into Neo4j from the processed/sanitized CSVs.
6. Ingest regulations into Chroma and the JSON regulation corpus.
7. Start the FastAPI backend.
8. Start the Streamlit frontend.

The checked-in processed datasets already make it possible to run the app without rebuilding every raw-data artifact from scratch.

## 3. Prerequisites

### Required

- Python 3.10 or newer
- Git
- Docker Desktop or Docker Engine with Compose

### Required for the default LLM path

- Ollama installed locally if you use the default provider from `app/core/config.py`

### Strongly recommended

- A CUDA-capable GPU if you want to use transcript extraction or heavy offline PDF extraction scripts

### Optional but important for some features

- Tesseract OCR installed and available on `PATH`
  - needed when scanned PDFs do not yield usable text through regular PDF parsing
- `beautifulsoup4` and `pypdf`
  - needed by `app/database/preprocess_eml.py`

## 4. Repository Layout

```text
iiitd_learning_pathway_tracker/
|-- app/
|   |-- core/
|   |-- database/
|   |-- graph/
|   |-- memory/
|   |-- prompts/
|   |-- routes/
|   |-- services/
|   `-- main.py                 # Streamlit frontend
|-- agents/                     # Older/parallel agent modules
|-- chroma_db/                  # Persistent Chroma store
|-- data/
|   |-- raw/
|   |-- processed/
|   |-- sanitized/
|   `-- memory/
|-- neo4j_data/                 # Created by docker compose
|-- scripts/                    # Smoke tests and helpers
|-- app/routes/main.py          # FastAPI app entrypoint
|-- docker-compose.yml
`-- requirements.txt
```

## 5. Python Environment Setup

Run every command below from the repository root:

```powershell
cd c:\path\to\iiitd_learning_pathway_tracker
```

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### Install dependencies

If you already know your PyTorch build, install that first. Example for CUDA 12.8:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

Then install the repo requirements:

```powershell
pip install -r requirements.txt
pip install beautifulsoup4 pypdf
```

Notes:

- `beautifulsoup4` and `pypdf` are needed for placement email/PDF preprocessing.
- `sentence-transformers` will download the embedding model used by `app/services/document_chunker.py` on first run if it is not already cached.
- Transcript extraction loads `Qwen/Qwen2-VL-7B-Instruct` and is heavy. That feature is optional for basic app startup.

## 6. Environment Variables

Create a `.env` file in the repository root.

Recommended minimal local `.env`:

```env
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2
REQUEST_TIMEOUT=300

NEO4J_URI=bolt://localhost:7687
NEO4J_USER=
NEO4J_PASSWORD=

SECRET_SALT=replace_this_with_a_long_random_secret

GROK_API_KEY=
GROK_BASE_URL=https://api.x.ai/v1
GROK_MODEL=grok-2-latest

NVIDIA_API_KEY=
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1
NVIDIA_MODEL=qwen/qwen2.5-7b-instruct
```

Important:

- The provided `docker-compose.yml` runs Neo4j with `NEO4J_AUTH=none`, so blank Neo4j username/password is valid for the default local setup.
- `SECRET_SALT` is needed by placement anonymization scripts.
- If you want a cloud LLM instead of Ollama, set `LLM_PROVIDER=nvidia` or `LLM_PROVIDER=grok` and provide the matching API key.

## 7. LLM Provider Setup

### Default local mode: Ollama

Install Ollama, then pull the default model used by the backend:

```powershell
ollama pull llama3.2
```

Start Ollama if it is not already running:

```powershell
ollama serve
```

The backend defaults to:

- `LLM_PROVIDER=ollama`
- `OLLAMA_BASE_URL=http://localhost:11434`
- `OLLAMA_MODEL=llama3.2`

### Optional cloud modes

If you switch to cloud models:

- NVIDIA mode uses `NVIDIA_API_KEY`
- Grok mode uses `GROK_API_KEY` or `XAI_API_KEY`

## 8. Neo4j First-Time Local Setup

The provided `docker-compose.yml` already defines the local Neo4j container.

### Start Neo4j

```powershell
docker compose up -d
```

This exposes:

- Neo4j Browser: `http://localhost:7474`
- Bolt: `bolt://localhost:7687`

### Check container status

```powershell
docker compose ps
```

### Open Neo4j Browser

Open:

- `http://localhost:7474`

Because `NEO4J_AUTH=none` is set in `docker-compose.yml`, the default database starts without login credentials.

### Verify the default local database

In Neo4j Browser, run:

```cypher
SHOW DATABASES;
```

Then switch to the default database:

```cypher
:use neo4j
```

You do not need a separate `CREATE DATABASE` step for the provided local Docker setup. The default `neo4j` database is the one the code expects.

### Optional: clear the graph before a fresh import

Only do this if you intentionally want to rebuild from scratch:

```cypher
MATCH (n) DETACH DELETE n;
```

### Optional: verify counts after ingest

```cypher
MATCH (n) RETURN labels(n) AS labels, count(*) AS count ORDER BY count DESC;
```

```cypher
MATCH ()-[r]->() RETURN type(r) AS rel, count(*) AS count ORDER BY count DESC;
```

## 9. Quickest Working Setup Using The Checked-In Data

If the repo already contains the current `data/processed/`, `data/sanitized/`, and `data/raw/regulations/` contents, this is the recommended first-time bootstrap path.

### Step 1: start Neo4j

```powershell
docker compose up -d
```

### Step 2: ingest the main knowledge graph into Neo4j

```powershell
python app/database/ingest_master_graph.py
```

This script reads:

- `data/sanitized/master_resumes.csv`
- `data/sanitized/master_grades.csv`
- `data/sanitized/grade_list.csv`
- `data/sanitized/placements_review.csv`
- `data/processed/course_directory.csv`
- `data/processed/grades_review.csv`
- `data/processed/project_list.csv`
- `data/processed/superset_company_data.csv`

and writes:

- `Student`, `Course`, `Professor`, `Skill`, `Company`, `Project` nodes
- relationships such as `TOOK`, `TEACHES`, `PLACED_AT`, `HAS_SKILL`, `OFFERS_PROJECT`, `REQUIRES_SKILL`, `REQUIRES_COURSE`

### Step 3: ingest regulations into Chroma and build the JSON corpus

```powershell
python app/database/ingest_regulations.py
```

This script reads PDFs from:

- `data/raw/regulations/`

and writes:

- `data/processed/regulation_chunk_corpus.json`
- `data/processed/regulation_ingestion_report.json`
- Chroma vectors into `chroma_db/`

Important runtime detail:

- The current retriever in `app/services/document_retriever.py` can fall back to `data/processed/regulation_chunk_corpus.json` even if Chroma is unavailable or partially broken.

## 10. Full Data Regeneration Pipeline From Raw Inputs

If you want to rebuild intermediate datasets from raw inputs instead of using the checked-in processed files, use the following order.

### 10.1 Course term mapping from timetable PDFs

```powershell
python app/database/map_course_terms.py
```

Input:

- `data/raw/course_directory.csv`
- timetable PDFs under `data/raw/course_tt/`

Output:

- `data/processed/course_directory_updated.csv`

If you want the master graph ingester to use the updated file, review it and then copy/rename it to:

- `data/processed/course_directory.csv`

### 10.2 Placement preprocessing from EML/PDF

```powershell
python app/database/preprocess_eml.py
```

Inputs:

- `data/raw/FT_Offers_Batch_Graduating_2026.eml`
- fallback: `data/raw/FT_Offers_Batch_Graduating_2026.pdf`

Output:

- `data/processed/placements_review.csv`

### 10.3 Grade statistics extraction from Excel files

```powershell
python app/database/ingest_course_stats.py
```

Inputs expected by the current script:

- `data/raw/_Data_Pending_DL.xlsx`
- `data/raw/Data_Monsoon_2025_Combined.xlsx`
- `data/raw/Data_Winter_2024_Combined.xlsx`

Output:

- `data/processed/grades_review.csv`

### 10.4 Transcript extraction from transcript PDFs

This is GPU-heavy and uses Qwen2-VL.

```powershell
python app/database/extract_pdfs_server.py
```

Input:

- `data/raw/transcripts_pdf/`

Output:

- `data/processed/master_grades.json`

### 10.5 Resume extraction from resume PDFs

Also GPU-heavy and uses Qwen2-VL.

```powershell
python app/database/extract_resumes.py
```

Input:

- `data/raw/resume/`

Output:

- `data/processed/master_resumes.json`

### 10.6 Project extraction from project documents

```powershell
python app/database/extract_projects_server.py
```

Input:

- `data/raw/projects_docs/`

Output:

- `data/processed/project_opportunities.csv`

### 10.7 Sanitize processed data for graph ingest

```powershell
python app/database/sanitize_data.py
```

Outputs:

- `data/sanitized/master_resumes.csv`
- `data/sanitized/master_grades.csv`
- `data/sanitized/grade_list.csv`
- `data/sanitized/placements_review.csv`

### 10.8 Ingest the unified knowledge graph

```powershell
python app/database/ingest_master_graph.py
```

### 10.9 Ingest regulations

```powershell
python app/database/ingest_regulations.py
```

## 11. Optional Individual Neo4j Ingestion Commands

If you want to run components separately instead of the unified graph ingest:

### Courses

```powershell
python app/database/ingest_courses.py
```

### Grades

```powershell
python app/database/ingest_grades.py
```

### Placements

```powershell
python app/database/ingest_placements.py
```

### Resume + placements combined flow

```powershell
python app/database/ingest_resumes_placements.py
```

### Project opportunities

```powershell
python app/database/ingest_labs.py
```

Use the unified script `app/database/ingest_master_graph.py` unless you have a specific reason to run piecemeal ingestion.

## 12. Backend Startup

Start the FastAPI backend from the repo root:

```powershell
uvicorn app.routes.main:app --reload --host 127.0.0.1 --port 8000
```

Health check:

- `http://127.0.0.1:8000/health`

Expected response:

```json
{"status":"ok"}
```

The backend requires:

- your LLM provider to be reachable,
- Neo4j to be available if you want graph-backed retrieval,
- Chroma / regulation corpus for regulation-heavy queries.

## 13. Frontend Startup

Start the Streamlit frontend in a separate terminal:

```powershell
streamlit run app/main.py
```

The frontend posts to:

- `http://127.0.0.1:8000/chat/query`

That URL is hardcoded in `app/main.py` as `BACKEND_URL = "http://127.0.0.1:8000"`.

If you change the backend port, update both the backend command and `BACKEND_URL`.

## 14. Smoke Tests

### API smoke test

Start the backend first, then run:

```powershell
python scripts/test_chat_api.py
```

### Graph smoke test

```powershell
python scripts/test_graph_smoke.py
```

## 15. Supported Uploads In The Running App

The Streamlit frontend currently supports:

- one resume file
- multiple transcript PDFs
- multiple regulation PDFs

From `app/main.py`:

- max transcript files: `5`
- max regulation files: `3`

At runtime:

- resumes are parsed from PDF or DOCX,
- transcripts are OCR/VLM extracted into structured course rows,
- regulations are chunked and stored for retrieval,
- uploaded artifacts are saved into session memory so later turns can reuse them.

## 16. Current Functionality Added In The Present Codebase

This section summarizes the current technical behavior, based on the code in `app/`.

### 16.1 LangGraph-based multi-stage advisor pipeline

Implemented in:

- `app/graph/builder.py`
- `app/graph/state.py`
- `app/graph/nodes/system_nodes.py`
- `app/graph/nodes/query_planner.py`
- `app/graph/nodes/agents_nodes.py`

Current flow:

1. Ingest request into graph state.
2. Load session memory.
3. Summarize and compact old chat history when needed.
4. Process optional uploaded resume/transcript/regulation files.
5. Store upload-derived artifacts.
6. Plan the query with structured routing output.
7. Load graph/tabular/profile/project/company context relevant to that intent.
8. Normalize context.
9. Retrieve regulation evidence when required.
10. Run academic analysis if needed.
11. Run career/profile analysis if needed.
12. Build a pathway graph if needed.
13. Produce the final answer.

### 16.2 Structured query planning with deterministic reconciliation

Implemented primarily in:

- `app/graph/nodes/query_planner.py`
- `app/graph/schemas/academic_planning.py`

What it now does:

- normalizes the LLM planner output into a strict schema,
- maps ambiguous intents into canonical ones,
- infers program scope such as `CSE_AI`, `CSE_GEN`, or `MTECH_RESEARCH_CSE`,
- detects course-planning, regulation, internship, TA-policy, research-funding, thesis-vs-capstone, pathway, and cohort-analytics queries,
- sets explicit flags like:
  - `requires_regulation_retrieval`
  - `requires_academic_analysis`
  - `requires_career_analysis`
  - `requires_pathway_generation`
- builds a Neo4j retrieval plan and academic task list,
- supports the added academic task `analyze_course_outcomes`.

### 16.3 Session memory with compaction

Implemented in:

- `app/memory/session_store.py`
- `app/graph/nodes/system_nodes.py`

Current behavior:

- chat turns are appended to `data/memory/session_memory.db`,
- per-session summaries are stored,
- upload artifacts are cached by session,
- after enough turns, old history is summarized and only the latest turns are kept as raw chat records.

### 16.4 Multi-file upload persistence and reuse

Implemented in:

- `app/routes/chat.py`
- `app/graph/nodes/system_nodes.py`

Current behavior:

- multiple transcript files are accepted,
- multiple regulation PDFs are accepted,
- previously uploaded files can be reused in later turns through session memory,
- upload metadata is stored as session artifacts and reused when the user continues the same session.

### 16.5 Regulation-aware chunking and scoped retrieval

Implemented in:

- `app/services/document_chunker.py`
- `app/services/chromadb_store.py`
- `app/services/document_retriever.py`
- `app/database/ingest_regulations.py`
- `app/graph/nodes/system_nodes.py`

Technical additions:

- dedicated `chunk_regulation_text(...)` instead of generic chunking,
- heading/list-item/paragraph aware segmentation,
- per-chunk metadata such as:
  - `section_heading`
  - `unit_types`
  - `contains_course_code`
  - `contains_requirement_keyword`
  - `contains_term_hint`
- scoped regulation metadata:
  - `regulation_scope`
  - `program_scope`
  - `policy_type`
- preloaded regulation corpus persisted to `data/processed/regulation_chunk_corpus.json`,
- hybrid retrieval that:
  - queries Chroma when available,
  - falls back to the JSON regulation corpus,
  - reranks candidates using lexical overlap plus metadata boosts,
- retrieval warnings are surfaced into reasoning context.

### 16.6 Graph-backed academic, career, and project retrieval

Implemented in:

- `app/services/data_repository.py`
- `app/services/neo4j_service.py`

Current behavior:

- loads transcript-backed and graph-backed student course history,
- loads course catalog and grade review context,
- loads graph-backed company matches from skill overlap,
- loads graph-backed project matches from skills and completed courses,
- merges uploaded evidence with stored graph evidence,
- filters context according to planner intent rather than loading everything blindly.

### 16.7 Deterministic academic analysis and analytics routing

Implemented in:

- `app/graph/nodes/agents_nodes.py`

Technical additions include:

- deterministic course-outcome analytics for cohort-style grade queries,
- deterministic regulation-course extraction when regulation retrieval is active,
- grounded academic synthesis that prefers evidence-backed recommendations,
- stricter handling of academic answers when evidence is missing.

### 16.8 Deterministic pathway graph generation, validation, and repair

Implemented in:

- `app/graph/nodes/agents_nodes.py`
- `app/graph/schemas/pathway_graph.py`

Current behavior:

- pathway requests can produce a structured pathway graph payload,
- deterministic graph construction is attempted first,
- graph payloads are schema-validated,
- malformed LLM graphs can be repaired,
- if repair still fails, a fallback pathway graph is generated,
- the final payload is returned to the frontend as structured JSON.

### 16.9 Safer final-answer synthesis

Implemented in:

- `app/graph/nodes/agents_nodes.py`

Current technical safeguards:

- unsupported company names can be rejected,
- unsupported academic advice can be rejected,
- the system can force deterministic synthesis when evidence is weak,
- multiple fallback levels exist:
  - primary LLM JSON answer,
  - fallback plain-text LLM answer,
  - fully deterministic final synthesis.

### 16.10 Improved Streamlit pathway visualization

Implemented in:

- `app/main.py`

Current UI additions:

- renders pathway graphs inline with `streamlit-agraph`,
- shortens node labels for readability,
- shows node details on selection,
- displays course code, credits, prerequisites, required courses, and placement relevance where present,
- supports multi-file uploads from the sidebar.

## 17. Known Caveats

### Transcript extraction is expensive

`extract_upload_file_data()` can call the local `Qwen2-VL-7B-Instruct` transcript extractor for transcript PDFs. This is a heavy path and is best run with a GPU.

### OCR depends on local Tesseract installation

For scanned PDFs, OCR falls back to `pytesseract`. If Tesseract is not installed system-wide, OCR-based extraction returns empty text rather than crashing.

### Placement preprocessing has extra package needs

`app/database/preprocess_eml.py` imports:

- `bs4`
- `pypdf`

Install:

```powershell
pip install beautifulsoup4 pypdf
```

### Regulation ingestion may partially succeed

The current regulation pipeline is intentionally resilient:

- Chroma storage may fail in some environments,
- but the script still writes `regulation_chunk_corpus.json`,
- and the runtime retriever can use that JSON corpus as fallback evidence.

### The backend requires an available LLM provider

Even if Neo4j and Chroma are up, the backend still needs:

- Ollama running locally, or
- valid NVIDIA / Grok credentials.

## 18. Recommended End-To-End First Run

If you want one clean sequence to get a fresh clone running locally:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install beautifulsoup4 pypdf
docker compose up -d
ollama pull llama3.2
python app/database/ingest_master_graph.py
python app/database/ingest_regulations.py
uvicorn app.routes.main:app --reload --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app/main.py
```

Then optionally test:

```powershell
python scripts/test_chat_api.py
```

## 19. Summary

This repository currently supports:

- local knowledge-graph backed advising with Neo4j,
- regulation retrieval with Chroma plus JSON fallback,
- session-aware multi-turn chat memory,
- resume/transcript/regulation uploads,
- academic analysis,
- career and company-fit analysis,
- project matching,
- regulation-grounded reasoning,
- pathway graph generation,
- Streamlit visualization of pathway outputs.

For most users cloning the repo, the practical path is:

1. use the existing `data/processed/` and `data/sanitized/`,
2. ingest Neo4j with `python app/database/ingest_master_graph.py`,
3. ingest regulations with `python app/database/ingest_regulations.py`,
4. start FastAPI,
5. start Streamlit.
