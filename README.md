# Learning-Agent: IIITD Learning Pathway Tracker

A local data engineering and agentic analytics pipeline for IIIT-Delhi M.Tech workflows.

The repository focuses on:
- ingesting course, grades, lab/project, placement, transcript, and resume data,
- producing cleaned intermediate datasets,
- loading selected data into Neo4j,
- enabling future recommendation/orchestration workflows through agent modules.

## 1) Repository Layout

- `agents/`: orchestration and task-level agent modules.
- `database/`: data extraction, preprocessing, and ingestion scripts.
- `data/raw/`: source input files (CSV, XLSX, EML, PDF, TXT).
- `data/processed/`: generated outputs for review and downstream ingestion.
- `model/`: ML training components (GCN-related).
- `frontend/`: app/UI layer (currently placeholder).
- `docker-compose.yml`: local Neo4j setup.

## 2) Local Setup (Detailed)

### 2.1 Prerequisites

- Python 3.10+
- Git
- Optional (for LLM/vision extraction scripts):
  - NVIDIA GPU + CUDA-compatible PyTorch
  - enough VRAM for `Qwen2-VL-7B-Instruct`

### 2.2 Clone and Environment

```bash
git clone https://github.com/Abhilash1602/Learning-Agent.git
cd Learning-Agent
python -m venv venv
```

Activate environment:

- Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

- Linux/macOS:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 2.3 Neo4j (Optional for ingestion scripts)

Run local Neo4j using Docker:

```bash
docker compose up -d
```

The provided compose file exposes:
- Browser: `http://localhost:7474`
- Bolt: `bolt://localhost:7687`

### 2.4 Environment Variables

Create/update `.env` in repository root:

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=
SECRET_SALT=change_this_to_a_random_secret
```

Notes:
- `SECRET_SALT` is required by placement ingestion for anonymized student hashing.
- if using `docker-compose.yml` with `NEO4J_AUTH=none`, user/password may not be required.

## 3) Input Data Formats (What each script expects)

### 3.1 `data/raw/course_directory.csv`
Used by:
- `database/map_course_terms.py`
- `database/ingest_courses.py`

Required columns for `ingest_courses.py`:
- `Course Name`
- `Course Acronym`
- `Course Code`
- `Prerequisites`
- `Professors`
- `Preferable Prerequisite` (or `Preferable Prerequisites`)
- `Credits`
- `Term` is optional (auto-created by `map_course_terms.py` output)

`Course Code` examples:
- `CSE525`
- `BIO101`
- `DES301A`

### 3.2 Timetable PDFs in `data/raw/course_tt/`
Used by:
- `database/map_course_terms.py`

Filename must contain one of these term keywords:
- `Winter`
- `Monsoon`
- `Summer`

Examples:
- `TT_Winter_Semester_2025.pdf`
- `TT_Monsoon_Term_2024.pdf`
- `TT_Summer_Term_2025.pdf`

Script behavior:
- reads only first few pages (to avoid visual timetable pages),
- extracts course codes with regex,
- maps terms to each code,
- writes `data/processed/course_directory_updated.csv`.

### 3.3 Grades Excel Workbooks in `data/raw/`
Used by:
- `database/ingest_grades.py`

Expected target files:
- `_Data_Pending_DL.xlsx`
- `Data_Monsoon_2025_Combined.xlsx`
- `Data_Winter_2024_Combined.xlsx`

Behavior:
- parses sheets,
- extracts course code(s), average grade, grade distribution,
- updates existing `Course` nodes in Neo4j,
- outputs review CSV at `data/processed/grades_review.csv`.

### 3.4 Placement Email File
Used by:
- `database/preprocess_eml.py`

Primary input:
- `data/raw/FT_Offers_Batch_Graduating_2026.eml`

Fallback input:
- `data/raw/FT_Offers_Batch_Graduating_2026.pdf`

Behavior:
- extracts placement records (`MT#####` roll numbers), company, offer date,
- writes review file: `data/processed/placements_review.csv`.

### 3.5 Placement Review CSV
Used by:
- `database/ingest_placements.py`

Required columns:
- `Rolno.`
- `company_name`
- `Offer_Date`

Behavior:
- hashes roll numbers using `SECRET_SALT`,
- ingests anonymized `Student`-`PLACED_AT`-`Company` relationships to Neo4j.

### 3.6 Transcript/Resume/Project Docs (Vision-LLM scripts)
Used by:
- `database/extract_pdfs_server.py`
- `database/extract_resumes.py`
- `database/extract_projects_server.py`

Input folders:
- transcripts PDFs: `data/raw/transcripts_pdf/`
- resume PDFs: `data/raw/resumes/`
- project docs: `data/raw/projects_docs/`

Outputs:
- transcript extraction JSON currently writes to `data/processed/master_grades.json`
- resume extraction JSON writes to `data/processed/master_resumes.json`
- project extraction writes to `data/processed/project_opportunities.csv`

Note: These scripts depend on `Qwen/Qwen2-VL-7B-Instruct` and GPU resources.

## 4) Commands to Run (Local)

Run from repository root with virtualenv active.

### 4.1 Build course-term mapping CSV

```bash
python database/map_course_terms.py
```

Output:
- `data/processed/course_directory_updated.csv`

### 4.2 Ingest courses into Neo4j

```bash
python database/ingest_courses.py
```

Input expected:
- `data/raw/course_directory.csv`

If you want term-enriched data loaded, replace source CSV with updated CSV first or adapt script path.

### 4.3 Preprocess placement email to review CSV

```bash
python database/preprocess_eml.py
```

Output:
- `data/processed/placements_review.csv`

### 4.4 Ingest placements into Neo4j (anonymized)

```bash
python database/ingest_placements.py
```

Requires:
- `.env` with `SECRET_SALT`

### 4.5 Ingest grades into Neo4j

```bash
python database/ingest_grades.py
```

Output review:
- `data/processed/grades_review.csv`

### 4.6 Vision extraction scripts (GPU-heavy)

```bash
python database/extract_pdfs_server.py
python database/extract_resumes.py
python database/extract_projects_server.py
```

## 5) Recommended Execution Order

1. `python database/map_course_terms.py`
2. `python database/preprocess_eml.py`
3. `python database/ingest_courses.py`
4. `python database/ingest_grades.py`
5. `python database/ingest_placements.py`
6. run vision extraction scripts as needed

## 6) Notes on the Newly Added Script

### `database/map_course_terms.py`

Purpose:
- Update course directory with inferred offering term(s) from timetable PDFs.

Core logic:
- initializes `course_term_map = {}` (code -> set of terms),
- iterates all `.pdf` files in `data/raw/course_tt/`,
- infers term from filename keywords,
- extracts text from first pages using `fitz` (fallback `pdfplumber`),
- regex extracts course codes (`[A-Z]{2,4}\s?\d{3}[A-Z]?`),
- maps terms per code without duplicates,
- writes `Term` column into `data/processed/course_directory_updated.csv`,
- fills missing mappings with `NA`,
- prints summary counts.

## 7) Troubleshooting

- `not a git repository`:
  - run `git init -b main` in repo root.

- Neo4j connection errors:
  - ensure `docker compose up -d` is running,
  - verify `.env` values.

- Missing timetable extraction:
  - ensure filenames include `Winter`/`Monsoon`/`Summer`,
  - ensure `Course Code` values are in expected format.

- Vision script OOM:
  - reduce image DPI and pages processed,
  - use smaller model variant or larger GPU.
