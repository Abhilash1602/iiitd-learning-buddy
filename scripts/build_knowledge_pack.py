"""Build the shareable knowledge pack from private IIITD data.

Run on the maintainer's machine only (it reads data/processed):

    python -m scripts.build_knowledge_pack            # writes knowledge_pack/
    python -m scripts.build_knowledge_pack --k 5 --out knowledge_pack

Three data tiers
----------------
A  Institutional reference data, copied (course directory, regulation rules and
   text, project postings, company postings, course grade statistics).
B  Aggregates derived from student records. Every group smaller than ``k``
   students is suppressed (k-anonymity), and no row refers to a student.
C  Student-level records (grades, resumes, placements, names, roll numbers).
   Read here, never written.

The build fails if the leak scan finds roll numbers, pseudonymous ids, local
paths, IIITD e-mail addresses or any student name in the output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import pandas as pd

from app.core.config import PROJECT_ROOT
from app.services.data_normalizer import (
    normalize_company_name,
    normalize_course_code,
    normalize_student_roll_number,
    parse_grade_distribution,
)
from app.services.knowledge_pack import PRIVATE_FILES, PRIVATE_SUBDIR, SAMPLE_SUBDIR
from app.services.privacy_checks import scan_directory
from app.services.skill_normalizer import extract_skills

PROCESSED = PROJECT_ROOT / "data" / "processed"
RAW_REGULATIONS = PROJECT_ROOT / "data" / "raw" / "regulations"
PACK_VERSION = "1.0"

# Tier A: copied under the same names the runtime already understands.
TIER_A_FILES = {
    "course_directory.csv": "Course catalogue: codes, credits, terms, prerequisites, instructors.",
    "CSE_course regulation.csv": "Course list from the M.Tech regulations.",
    "CSE_course_regulation_structured.csv": "Requirement buckets per program scope.",
    "project_list.csv": "Faculty project postings (capstone/thesis/IP).",
    "superset_company_data.csv": "Company postings: role, location, CTC, eligibility.",
}

# Fields stripped from the regulation corpus (machine-specific or noisy).
CORPUS_DROP_KEYS = {"ingest_path"}

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
EMAIL_PLACEHOLDER = "[e-mail removed: see the faculty page]"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_csv(name: str) -> pd.DataFrame:
    path = PROCESSED / name
    if not path.exists():
        print(f"  ! missing {path.relative_to(PROJECT_ROOT)}; skipped")
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str).fillna("")


def _course_codes(value: str) -> list[str]:
    codes = []
    for part in str(value or "").replace(",", "/").split("/"):
        code = normalize_course_code(part)
        if code:
            codes.append(code)
    return codes


# --------------------------------------------------------------------------- #
# Tier A
# --------------------------------------------------------------------------- #
def copy_tier_a(out: Path) -> list[dict]:
    entries = []
    for name, description in TIER_A_FILES.items():
        source = PROCESSED / name
        if not source.exists():
            print(f"  ! missing {name}; skipped")
            continue
        df = pd.read_csv(source, dtype=str).fillna("")
        df = df.apply(lambda column: column.str.replace(EMAIL_RE, EMAIL_PLACEHOLDER, regex=True))
        df.to_csv(out / name, index=False)
        entries.append({"file": name, "tier": "A", "description": description})
    return entries


def build_regulation_corpus(out: Path) -> list[dict]:
    source = PROCESSED / "regulation_chunk_corpus.json"
    entries = []
    if source.exists():
        payload = json.loads(source.read_text(encoding="utf-8"))
        for document in payload.get("documents", []):
            for key in CORPUS_DROP_KEYS:
                document.pop(key, None)
        (out / source.name).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        entries.append({"file": source.name, "tier": "A",
                        "description": "Pre-chunked regulation text for retrieval."})

    if RAW_REGULATIONS.exists():
        target = out / "regulations"
        target.mkdir(exist_ok=True)
        for pdf in sorted(RAW_REGULATIONS.glob("*.pdf")):
            shutil.copy2(pdf, target / pdf.name)
            entries.append({"file": f"regulations/{pdf.name}", "tier": "A",
                            "description": "Published regulation document."})
    return entries


def build_course_grade_stats(out: Path, k: int) -> list[dict]:
    df = _read_csv("grades_review.csv")
    if df.empty:
        return []
    rows, suppressed = [], 0
    for _, row in df.iterrows():
        distribution = parse_grade_distribution(row.get("grade_dist", ""))
        total = sum(v for v in distribution.values() if isinstance(v, (int, float)))
        keep = total >= k
        suppressed += 0 if keep else 1
        rows.append({
            "course_codes": row.get("course_codes", ""),
            "average_grade": row.get("average_grade", "") if keep else "",
            "grade_dist": json.dumps(distribution) if keep else "",
            "class_size_band": _band(total, k),
            "remarks": row.get("remarks", ""),
        })
    pd.DataFrame(rows).to_csv(out / "grades_review.csv", index=False)
    print(f"  course grade stats: {len(rows)} courses, {suppressed} distributions suppressed (<{k})")
    return [{"file": "grades_review.csv", "tier": "A",
             "description": f"Course grade distributions; classes under {k} suppressed."}]


# --------------------------------------------------------------------------- #
# Tier B: aggregates of student records
# --------------------------------------------------------------------------- #
def _band(count: int, k: int) -> str:
    if count < k:
        return f"<{k}"
    if count < 10:
        return f"{k}-9"
    if count < 25:
        return "10-24"
    return "25+"


def build_course_cohort_stats(out: Path, k: int) -> list[dict]:
    grades = _read_csv("master_grades.csv")
    if grades.empty:
        return []
    grades["roll"] = grades["Roll_Number"].map(normalize_student_roll_number)
    grades["code"] = grades["Course_Code"].map(normalize_course_code)
    grades["semester"] = grades["Semester"].str.strip()
    grades = grades[(grades.roll != "") & (grades.code != "")]

    stats = []
    for code, group in grades.groupby("code"):
        students = group.roll.nunique()
        if students < k:
            continue
        semester_counts = Counter(s for s in group.semester if s)
        typical, typical_n = (semester_counts.most_common(1) or [("", 0)])[0]
        stats.append({
            "course_code": code,
            "course_name": group["Course_Name"].iloc[0],
            "mtech_students_band": _band(students, k),
            "typical_semester": typical if typical_n >= k else "",
        })
    pd.DataFrame(stats).to_csv(out / "course_cohort_stats.csv", index=False)

    # Courses taken together by at least k students.
    by_student = grades.groupby("roll")["code"].apply(lambda s: sorted(set(s)))
    pair_counts: Counter = Counter()
    for codes in by_student:
        pair_counts.update(combinations(codes, 2))
    pairs = [{"course_a": a, "course_b": b, "students_band": _band(n, k)}
             for (a, b), n in sorted(pair_counts.items(), key=lambda kv: (-kv[1], kv[0])) if n >= k]
    pd.DataFrame(pairs).to_csv(out / "course_coenrollment.csv", index=False)

    print(f"  cohort stats: {len(stats)} courses with >= {k} M.Tech students, {len(pairs)} co-enrolled pairs")
    return [
        {"file": "course_cohort_stats.csv", "tier": "B",
         "description": f"How many M.Tech students took each course (banded) and when; courses under {k} omitted."},
        {"file": "course_coenrollment.csv", "tier": "B",
         "description": f"Course pairs taken together by at least {k} students."},
    ]


def _resume_skills(resumes: pd.DataFrame) -> dict[str, list[str]]:
    skills_by_roll: dict[str, list[str]] = {}
    for _, row in resumes.iterrows():
        roll = normalize_student_roll_number(row.get("Roll_Number", ""))
        if not roll:
            continue
        text = " , ".join(str(row.get(c, "")) for c in ("Technical_Skills", "Work_Experience", "Projects_Summarized"))
        skills_by_roll[roll] = extract_skills(text)
    return skills_by_roll


def build_placement_aggregates(out: Path, k: int, private_terms: list[str]) -> list[dict]:
    placements = _read_csv("placements_review.csv")
    resumes = _read_csv("master_resumes.csv")
    if placements.empty:
        return []
    placements["roll"] = placements["Rolno."].map(normalize_student_roll_number)
    placements["company"] = placements["company_name"].map(normalize_company_name)
    placements = placements[(placements.roll != "") & (placements.company != "")]
    # Drop rows whose "company" is really a parsing artefact containing a student.
    lowered_terms = [t.lower() for t in private_terms if len(t) >= 6]
    bad = placements.company.map(
        lambda c: bool(re.search(r"MT\d{5}", c, re.I)) or any(t in c.lower() for t in lowered_terms))
    if bad.any():
        print(f"  dropped {int(bad.sum())} placement row(s) with a malformed company name")
    placements = placements[~bad]

    company_students = placements.groupby("company")["roll"].nunique().sort_values(ascending=False)
    company_rows = [{"company_name": company, "offers_band": _band(n, k), "meets_k": n >= k}
                    for company, n in company_students.items()]
    pd.DataFrame(company_rows).to_csv(out / "company_placement_stats.csv", index=False)

    skills_by_roll = _resume_skills(resumes) if not resumes.empty else {}
    placed_with_resume = [r for r in placements.roll.unique() if r in skills_by_roll]

    # Skill prevalence among all placed students with a resume.
    skill_counts = Counter(s for r in placed_with_resume for s in skills_by_roll[r])
    profile_rows = []
    if len(placed_with_resume) >= k:
        profile_rows = [{"skill": skill, "share_of_placed_students": round(n / len(placed_with_resume), 1)}
                        for skill, n in sorted(skill_counts.items(), key=lambda kv: (-kv[1], kv[0])) if n >= k]
    pd.DataFrame(profile_rows).to_csv(out / "placed_skill_profile.csv", index=False)

    # Skill prevalence per company, only for companies with >= k placed resumes.
    company_skill_rows = []
    rolls_by_company: dict[str, set] = defaultdict(set)
    for _, row in placements.iterrows():
        if row.roll in skills_by_roll:
            rolls_by_company[row.company].add(row.roll)
    for company, rolls in sorted(rolls_by_company.items()):
        if len(rolls) < k:
            continue
        counts = Counter(s for r in rolls for s in skills_by_roll[r])
        for skill, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if n >= k:
                company_skill_rows.append({"company_name": company, "skill": skill,
                                           "share_of_placed_students": round(n / len(rolls), 1)})
    pd.DataFrame(company_skill_rows, columns=["company_name", "skill", "share_of_placed_students"]).to_csv(
        out / "company_skill_signals.csv", index=False)

    print(f"  placements: {len(company_rows)} companies ({int(sum(r['meets_k'] for r in company_rows))} with >= {k}),"
          f" {len(profile_rows)} common skills, {len(company_skill_rows)} company-skill signals")
    return [
        {"file": "company_placement_stats.csv", "tier": "B",
         "description": f"Offers per company, banded; exact counts never shipped, bands under {k} shown as <{k}."},
        {"file": "placed_skill_profile.csv", "tier": "B",
         "description": f"Share of placed students listing each skill (skills held by >= {k})."},
        {"file": "company_skill_signals.csv", "tier": "B",
         "description": f"Skill shares per company, companies and skills with >= {k} students only."},
    ]


# --------------------------------------------------------------------------- #
# Tier B: career-trajectory statistics (replaces the experimental GNN)
# --------------------------------------------------------------------------- #
AI_ROLE_RE = re.compile(r"\b(ai|ml|machine learning|data scien\w*|deep learning|nlp|vision|research|analytics?)\b", re.I)
SDE_ROLE_RE = re.compile(r"\b(sde|software|developer|full ?stack|backend|front ?end|engineer)\b", re.I)
SYSTEMS_NAME_RE = re.compile(r"system|network|database|distributed|compiler|security|cloud|operating|parallel", re.I)
AI_NAME_RE = re.compile(r"learning|intelligence|vision|language|neural|data mining|reinforcement|deep|statistic", re.I)
CGPA_EDGES = [0.0, 7.0, 7.5, 8.0, 8.5, 10.01]


def _rate(x: int, n: int) -> dict:
    """Jeffreys 80% interval; rates rounded to 10% and clipped to 10-90% so no band reads 'all' or 'none'."""
    from scipy.stats import beta

    lo, hi = beta.ppf([0.1, 0.9], x + 0.5, n - x + 0.5)

    def r(v: float) -> float:
        return round(min(max(round(v * 10) / 10, 0.1), 0.9), 1)

    return {"rate": r(x / n), "interval": [r(lo), r(hi)]}


def _merge_bands(values: list[float], edges: list[float], min_n: int, keep: float) -> list[tuple[float, float]]:
    """Merge neighbouring CGPA bands until each holds >= min_n students; keep the `keep` boundary if possible."""
    def merge(side_edges: list[float]) -> list[tuple[float, float]]:
        bands = list(zip(side_edges[:-1], side_edges[1:]))
        changed = True
        while changed and len(bands) > 1:
            changed = False
            for i, (lo, hi) in enumerate(bands):
                if sum(lo <= v < hi for v in values) < min_n:
                    j = i + 1 if i + 1 < len(bands) else i - 1
                    a, b = sorted((i, j))
                    bands[a:b + 1] = [(bands[a][0], bands[b][1])]
                    changed = True
                    break
        return bands

    left, right = [e for e in edges if e <= keep], [e for e in edges if e >= keep]
    bands = merge(left) + merge(right)
    if any(sum(lo <= v < hi for v in values) < min_n for lo, hi in bands):
        bands = merge(edges)  # one side too small on its own
    return bands


def _company_roles() -> dict[str, str]:
    superset = _read_csv("superset_company_data.csv")
    roles: dict[str, set[str]] = defaultdict(set)
    for _, row in superset.iterrows():
        company = normalize_company_name(row.get("Company Name", ""))
        role = str(row.get("Role", ""))
        if not company:
            continue
        roles[company].add("AI/ML" if AI_ROLE_RE.search(role) else "SDE" if SDE_ROLE_RE.search(role) else "Other")
    return {c: next(iter(r)) for c, r in roles.items() if len(r) == 1}  # ambiguous companies stay unlabelled


def _role_mix(roles: list[str], k: int) -> dict:
    known = [r for r in roles if r]
    counts = Counter(known)
    mix = {}
    for label in ("AI/ML", "SDE", "Other"):
        n = counts.get(label, 0)
        mix[label] = round(n / len(known), 1) if known and n >= k else f"<{k}"
    coverage = round(len(known) / len(roles), 1) if roles else 0.0
    return {"shares": mix, "known_role_band": _band(len(known), k), "coverage": coverage,
            "confidence": "low" if coverage < 0.5 or len(known) < 2 * k else "ok"}


def build_trajectory_stats(out: Path, k: int) -> list[dict]:
    grade_list = _read_csv("grade_list.csv")
    placements = _read_csv("placements_review.csv")
    if grade_list.empty or placements.empty:
        return []
    min_band = max(2 * k, 10)
    students = pd.DataFrame({
        "roll": grade_list["Roll No"].map(normalize_student_roll_number),
        "cgpa": pd.to_numeric(grade_list["CPI"], errors="coerce"),
    }).dropna()
    students = students[students.roll != ""].drop_duplicates("roll")
    placements["roll"] = placements["Rolno."].map(normalize_student_roll_number)
    placements["company"] = placements["company_name"].map(normalize_company_name)
    company_role = _company_roles()
    role_by_roll: dict[str, str] = {}
    for _, row in placements.iterrows():
        role = company_role.get(row.company, "")
        if row.roll and (row.roll not in role_by_roll or (role and not role_by_roll[row.roll])):
            role_by_roll[row.roll] = role
    students["placed"] = students.roll.isin(set(placements.roll))
    students["role"] = students.roll.map(lambda r: role_by_roll.get(r, ""))

    overall = {"n_band": _band(len(students), k), **_rate(int(students.placed.sum()), len(students))}
    band_rows = []
    for lo, hi in _merge_bands(students.cgpa.tolist(), CGPA_EDGES, min_band, 7.5):
        group = students[(students.cgpa >= lo) & (students.cgpa < hi)]
        if len(group) < min_band:
            continue
        band_rows.append({
            "label": f"{lo:g}-{min(hi, 10):g}", "min_cgpa": lo, "max_cgpa": min(hi, 10.0),
            "n_band": _band(len(group), k), **_rate(int(group.placed.sum()), len(group)),
            "role_mix": _role_mix(group[group.placed].role.tolist(), k),
        })

    # Pooled statistics on each side of the 7.5 split the trajectory tree branches on.
    split_rows = {}
    for key, mask in ((">=7.5", students.cgpa >= 7.5), ("<7.5", students.cgpa < 7.5)):
        group = students[mask]
        if len(group) >= min_band:
            split_rows[key] = {"n_band": _band(len(group), k), **_rate(int(group.placed.sum()), len(group)),
                               "role_mix": _role_mix(group[group.placed].role.tolist(), k)}
        else:
            split_rows[key] = {"n_band": _band(len(group), k), "data_quality": "insufficient"}

    # Second-semester course focus (weak signal: few students have both grades and outcomes).
    grades = _read_csv("master_grades.csv")
    focus_rows = []
    if not grades.empty:
        grades["roll"] = grades["Roll_Number"].map(normalize_student_roll_number)
        grades["code"] = grades["Course_Code"].map(normalize_course_code)
        sem2 = grades[grades["Semester"].astype(str).str.strip().str.lower().isin({"sem 2", "semester 2"})]
        focus_by_roll = {}
        for roll, group in sem2.groupby("roll"):
            ai = sum(bool(AI_NAME_RE.search(str(n))) for n in group["Course_Name"])
            systems = sum(bool(SYSTEMS_NAME_RE.search(str(n))) for n in group["Course_Name"])
            focus_by_roll[roll] = "AI-heavy" if ai > systems and ai >= 2 else (
                "Systems-heavy" if systems > ai and systems >= 2 else "Mixed")
        merged = students[students.roll.isin(focus_by_roll)].copy()
        merged["focus"] = merged.roll.map(focus_by_roll)
        for focus in ("AI-heavy", "Systems-heavy", "Mixed"):
            group = merged[merged.focus == focus]
            row = {"focus": focus, "n_band": _band(len(group), k)}
            if len(group) >= min_band:
                row.update(_rate(int(group.placed.sum()), len(group)))
                row["role_mix"] = _role_mix(group[group.placed].role.tolist(), k)
            else:
                row["data_quality"] = "insufficient"
            focus_rows.append(row)

    stats = {
        "version": 1,
        "k_anonymity": k,
        "min_band_size": min_band,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "overall": overall,
        "cgpa_bands": band_rows,
        "split_7_5": split_rows,
        "sem2_focus": focus_rows,
        "methodology": {
            "population": "One M.Tech CSE batch with a recorded CGPA, matched to that batch's placement offers.",
            "placed": "Has at least one recorded full-time offer. 'Not placed' also includes students who did "
                      "not sit for placements (research, higher studies), so rates are lower bounds.",
            "rates": "Rounded to 10% and clipped to 10-90%; intervals are Jeffreys 80% credible intervals.",
            "roles": "Role type comes from public company postings; companies posting several role types "
                     "are left unlabelled, so role shares cover only part of each band.",
            "suppression": f"Bands smaller than {min_band} are merged; role or course cells under {k} show '<{k}'.",
        },
    }
    (out / "trajectory_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"  trajectory: {len(band_rows)} CGPA bands, {sum('rate' in r for r in focus_rows)} sem-2 focus groups with data")
    return [{"file": "trajectory_stats.json", "tier": "B",
             "description": f"Placement rate and role mix by CGPA band and 2nd-semester focus; bands >= {min_band} "
                            f"students, rates rounded and clipped, cells under {k} suppressed."}]


# --------------------------------------------------------------------------- #
def _public_names() -> set[str]:
    """Faculty names already public in tier A files (exempt from the name check)."""
    names: set[str] = set()
    for name, column in (("project_list.csv", "Professors Name"), ("course_directory.csv", "Professors")):
        df = _read_csv(name)
        if column in df.columns:
            for cell in df[column]:
                names.update(part.strip().lower() for part in re.split(r"[,;&/]|\band\b", cell) if part.strip())
                names.add(cell.strip().lower())
    return names


def _private_terms() -> list[str]:
    """Student names and roll numbers that must never appear in the pack."""
    terms: set[str] = set()
    for name, columns in {
        "grade_list.csv": ["Name", "Roll No"],
        "placements_review.csv": ["Name", "Rolno."],
        "master_grades.csv": ["Roll_Number"],
        "master_resumes.csv": ["Roll_Number", "10th_School", "12th_School"],
    }.items():
        df = _read_csv(name)
        for column in columns:
            if column in df.columns:
                terms.update(str(v).strip() for v in df[column] if str(v).strip())
    public = _public_names()
    exempt = {t for t in terms if any(t.lower() in name for name in public)}
    if exempt:
        print(f"  {len(exempt)} private term(s) equal a public faculty name; exempted from the name check")
    return sorted(terms - exempt)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, default=5, help="minimum group size (default 5)")
    parser.add_argument("--out", default="knowledge_pack", help="output directory")
    args = parser.parse_args()

    out = (PROJECT_ROOT / args.out).resolve()
    staging = out.parent / f"{out.name}_build_tmp"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    print(f"Building knowledge pack (k={args.k}) from {PROCESSED.relative_to(PROJECT_ROOT)}")
    private_terms = _private_terms()
    entries = []
    entries += copy_tier_a(staging)
    # Public snapshots from scripts/refresh_public_data.py (techtree, faculty pages), so a
    # rebuild keeps the latest refresh.
    from scripts.refresh_public_data import apply_public_snapshots

    entries += apply_public_snapshots(staging)
    entries += build_regulation_corpus(staging)
    entries += build_course_grade_stats(staging, args.k)
    entries += build_course_cohort_stats(staging, args.k)
    entries += build_placement_aggregates(staging, args.k, private_terms)
    entries += build_trajectory_stats(staging, args.k)

    findings = scan_directory(staging, private_terms)
    if findings:
        print("\nLEAK CHECK FAILED; pack not written:")
        for file, problems in findings.items():
            print(f"  {file}: {'; '.join(problems)}")
        shutil.rmtree(staging)
        return 1

    # Institutional aggregates (grades, placements, resumes, Superset, projects) go to private/,
    # which is gitignored; the committed pack holds only public-source files. A public clone
    # reads the synthetic look-alikes in sample/ instead (scripts/make_sample_pack.py).
    private_dir = staging / PRIVATE_SUBDIR
    private_dir.mkdir()
    public_entries, private_entries = [], []
    for entry in entries:
        if entry["file"] in PRIVATE_FILES:
            shutil.move(str(staging / entry["file"]), str(private_dir / entry["file"]))
            entry["sha256"] = _sha256(private_dir / entry["file"])
            private_entries.append(entry)
        else:
            entry["sha256"] = _sha256(staging / entry["file"])
            public_entries.append(entry)
    built_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest = {
        "pack_version": PACK_VERSION,
        "built_at": built_at,
        "k_anonymity": args.k,
        "privacy": "No student-level rows. Tier B groups smaller than k are suppressed. Files derived from "
                   "institutional records live in private/ (never committed); public clones use sample/.",
        "private_files": sorted(PRIVATE_FILES),
        "files": public_entries,
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (private_dir / "manifest.json").write_text(json.dumps(
        {"built_at": built_at, "k_anonymity": args.k, "files": private_entries}, indent=2), encoding="utf-8")

    sample = out / SAMPLE_SUBDIR
    if sample.exists():
        shutil.copytree(sample, staging / SAMPLE_SUBDIR)
    if out.exists():
        shutil.rmtree(out)
    staging.rename(out)
    print(f"\nLeak check passed. Wrote {len(public_entries)} public files to {out.relative_to(PROJECT_ROOT)}/"
          f" and {len(private_entries)} private files to {out.relative_to(PROJECT_ROOT)}/{PRIVATE_SUBDIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
