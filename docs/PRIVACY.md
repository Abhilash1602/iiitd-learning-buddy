# Privacy design

The advisor is built from IIIT-Delhi student records, but no student-level record ever
leaves the maintainer's machine. The data is split into three tiers.

| Tier | What | Where it lives | Shipped? |
|---|---|---|---|
| A | Institutional reference data: course directory, regulation rules and text, faculty project postings, company postings, course grade distributions, faculty research areas from public profile pages | `knowledge_pack/`, `data/public/` | Yes |
| B | Aggregates of student records: course popularity and typical semester, course co-enrollment, offers per company, skill prevalence among placed students, placement rate and role mix by CGPA band | `knowledge_pack/` | Yes, with k-anonymity |
| C | Student-level records: grades, CPI, resumes, placements, names, roll numbers | `data/processed`, `data/raw` | **Never** |

## How the knowledge pack is built

```powershell
python -m scripts.build_knowledge_pack --k 5
```

- **Small groups are suppressed.** Every tier-B group with fewer than *k* students (default 5) is dropped.
- **Counts are banded.** Counts are shipped as bands such as `<5`, `5-9`, `10-24` and `25+`, never exact numbers.
- **Skill shares are rounded.** Shares are rounded to one decimal.
- **E-mail addresses are redacted.** They are removed from the copied tier-A files.
- **Machine-specific paths are stripped.** The regulation corpus loses its local file paths.
- **A leak scan gates the build.** It runs before anything is written, and the build fails if the output contains any of these:
  - a roll number (`MT\d{5}`) or a pseudonymous id (`Student_…`);
  - a 64-character hash;
  - an `@iiitd.ac.in` address;
  - a local Windows user path;
  - any student name, roll number or school name from the private files.
- **One exception applies.** Faculty names already public in the project or course files are exempt from the name check.

`tests/test_knowledge_pack_privacy.py` re-checks the committed pack and `data/public/` in CI.

### Trajectory statistics (`trajectory_stats.json`)

These replace the retired placement GNN. They are built from the CGPA list and the placement
list, joined in memory on the maintainer's machine. The rules:

- **Bands.** CGPA bands are merged with their neighbours until each holds at least 10
  students. The 7.5 split is always kept.
- **Rates.** Each rate is a Jeffreys-prior estimate rounded to 10% and clipped to 10–90%, so
  no band can reveal "everyone" or "no one". The 80% interval is rounded the same way.
- **Sizes.** Band sizes are shipped as bands (`10-24`), never as counts.
- **Role mix.** The share of AI/ML, SDE and other roles among placed students is shipped only
  where at least k students have a known role. It is marked low-confidence when role labels
  cover less than half the band.
- **Course groups.** Second-semester course groups below k are suppressed. Most of them are,
  and the UI says "not enough data".

### Public data refresh (`scripts/refresh_public_data.py`)

The refresh reads only public pages:
- the IIITD techtree course feed;
- the faculty listing and each faculty member's profile page.

It honours `robots.txt` and refuses to crawl if `robots.txt` cannot be read. From faculty
pages it keeps the name, designation, departments, research interests, labs and profile URL.
E-mail addresses and photos are never stored, and the leak scan runs before anything is
written.

## At runtime

- **Pack data only.** The backend reads only `knowledge_pack/` (see `app/services/knowledge_pack.py`).
- **Personalization comes from uploads.** It uses the transcript and resume the student uploads, nothing else.
- **No roll-number lookups.** A roll number never retrieves institutional records.
- **Uploads stay in the session.** They are stored only in that session's SQLite artifacts. `DELETE /chat/session/{id}` removes them, and sessions expire after `SESSION_TTL_DAYS`.
- **Neo4j holds no Student nodes.** It contains only courses, professors, projects, companies, skills and aggregate edges.
- **Local by default.** With `LLM_PROVIDER=ollama` nothing leaves the machine. With a cloud provider, the prompt holds pack data and the student's own uploads.
- **The student profile is local and persistent.** The `profiles`, `profile_courses`, `profile_terms`, `profile_skills`, `profile_answers` and `profile_rules` tables live in the same local SQLite file as the sessions.
  - Profiles do not expire, because the student builds them on purpose.
  - "Delete my profile" (`DELETE /profile/{id}`) removes every row.
  - The profile id sits in the page URL. Anyone with access to that browser and machine can open it, so use a private window on a shared computer.
- **The decision agent is local unless a key is set.** By default the decision agent asks the local model.
  - It switches to the hosted Jev API only when `JEV_API_KEY` is set, and the UI shows which backend is active.
  - Even then it sends only the question and a minimised context of derived fields: CGPA, course names with grades, skill and interest names, and resume project titles. Raw documents, names, roll numbers and contact details are never sent.

## Pseudonymization (maintainer pipeline only)

Scripts that still need a stable student key use `hash_student_id()`. It is HMAC-SHA256 keyed by `SECRET_SALT` from `.env`. Pseudonymous ids are still personal data and stay in tier C.

## Distribution

- **The Docker build context is an allowlist.** `.dockerignore` excludes everything except
  the code, the `knowledge_pack/` and the synthetic eval fixtures, so `data/`, `chroma_db/`,
  `neo4j_data/`, `models/` and `.env` cannot reach an image even by mistake.
- **The image was checked.** The leak scan over a built image found no student data. Only
  the fictional fixture ids (`MT00000`, `MT00001`) and the scanner's own patterns matched.
- **The graph was checked.** After `init`, Neo4j holds only `Course`, `Professor`,
  `Company`, `Skill` and `Project` nodes; `MATCH (s:Student)` returns 0.
