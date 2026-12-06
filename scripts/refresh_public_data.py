"""Refresh the public (tier A) reference data from IIIT-Delhi's public websites.

    python -m scripts.refresh_public_data                 # both sources, apply to knowledge_pack/
    python -m scripts.refresh_public_data --only techtree # course directory only
    python -m scripts.refresh_public_data --dry-run       # fetch and report, write nothing

Sources (both public, no login):
  techtree   https://techtree.iiitd.edu.in/static/Courses.json, the feed behind the
             semester's interactive course directory (codes, credits, term, instructors,
             prerequisites, antirequisites).
  faculty    https://www.iiitd.ac.in/people/faculty and each regular faculty member's public
             profile page (research interests, affiliated centres and labs).

What is kept: course fields, and for faculty only the name, designation, departments,
research interests, labs and the profile URL. E-mail addresses and photos are never stored.

robots.txt is honoured, requests are spaced out (``--delay``), and the result goes through
the same leak scan as the knowledge pack before anything is written. Snapshots are saved
under data/public/ (committed: public data) and merged into knowledge_pack/; the pack builder
merges the same snapshots on every rebuild, so a rebuild never loses a refresh.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib import robotparser
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests

from app.core.config import PROJECT_ROOT
from app.services.advisor_tools import expand_course_codes
from app.services.privacy_checks import scan_text

try:  # use the OS certificate store: www.iiitd.ac.in serves an incomplete chain that certifi rejects
    import truststore

    truststore.inject_into_ssl()
except ImportError:  # pragma: no cover
    pass

PUBLIC_DIR = PROJECT_ROOT / "data" / "public"
PACK_DIR = PROJECT_ROOT / "knowledge_pack"
TECHTREE_URL = "https://techtree.iiitd.edu.in/static/Courses.json"
FACULTY_URL = "https://www.iiitd.ac.in/people/faculty"
USER_AGENT = "iiitd-pathway-advisor-refresh/1.0 (academic project; polite crawler)"

TECHTREE_FILE = "techtree_courses.csv"
FACULTY_FILE = "faculty_research.csv"
DIRECTORY_COLUMNS = ["Course Name", "Course Acronym", "Course Code", "Prerequisites", "Professors",
                     "Preferable Prerequisites", "Credits", "Term", "Latest Term", "Antirequisites", "Cluster",
                     "Source"]
FACULTY_COLUMNS = ["professor", "designation", "departments", "research_interests", "labs", "profile_url"]
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")


# --------------------------------------------------------------------------- #
# Polite fetching
# --------------------------------------------------------------------------- #
class Fetcher:
    def __init__(self, delay: float):
        self.delay = delay
        self.session = requests.Session()
        self.session.headers["User-Agent"] = USER_AGENT
        self._robots: dict[str, robotparser.RobotFileParser] = {}
        self._last = 0.0

    def allowed(self, url: str) -> bool:
        host = urlparse(url)
        base = f"{host.scheme}://{host.netloc}"
        if base not in self._robots:
            parser = robotparser.RobotFileParser()
            try:
                response = self.session.get(f"{base}/robots.txt", timeout=20)
            except requests.RequestException as error:
                # Unreachable robots.txt: stay out rather than guess.
                raise PermissionError(f"could not read {base}/robots.txt ({error.__class__.__name__})") from error
            if response.status_code >= 500:
                raise PermissionError(f"{base}/robots.txt returned HTTP {response.status_code}")
            is_robots = response.ok and "text/plain" in response.headers.get("content-type", "")
            # A site without robots.txt (4xx, or an HTML page in its place) allows everything.
            parser.parse(response.text.splitlines() if is_robots else [])
            self._robots[base] = parser
        return self._robots[base].can_fetch(USER_AGENT, url)

    def get(self, url: str) -> requests.Response:
        if not self.allowed(url):
            raise PermissionError(f"robots.txt disallows {url}")
        wait = self.delay - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        response = self.session.get(url, timeout=30)
        self._last = time.monotonic()
        response.raise_for_status()
        return response


# --------------------------------------------------------------------------- #
# Techtree course directory
# --------------------------------------------------------------------------- #
def _clean(value) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip().strip('"').strip()
    return "" if text.lower() in {"none", "nan", "-", "na", "n/a"} else text


def parse_techtree(payload: dict) -> pd.DataFrame:
    rows = []
    for item in payload.get("data") or []:
        code = _clean(item.get("Course Code")).replace(" ", "")
        if not code:
            continue
        rows.append({
            "Course Name": _clean(str(item.get("Course Name") or "").split(" # ")[0]),
            "Course Acronym": _clean(item.get("Course Acronym")),
            "Course Code": code,
            "Prerequisites": _clean(item.get("Prerequisites")),
            "Professors": _clean(item.get("Professor")),
            "Preferable Prerequisites": _clean(item.get("Preferable_Prerequisites")),
            "Credits": _clean(item.get("Credits")),
            "Term": _clean(item.get("Semester")),
            "Latest Term": _clean(item.get("Semester")),
            "Antirequisites": _clean(item.get("Antirequisites")),
            "Cluster": _clean(item.get("Cluster")),
            "Source": "techtree",
        })
    frame = pd.DataFrame(rows, columns=DIRECTORY_COLUMNS).drop_duplicates("Course Code", keep="last")
    return frame.sort_values("Course Code").reset_index(drop=True)


TERM_ORDER = ["Monsoon", "Winter", "Summer"]


def _terms(value: str) -> list[str]:
    found = {t for t in TERM_ORDER if t.lower() in str(value or "").lower()}
    return [t for t in TERM_ORDER if t in found]


def merge_course_directory(current: pd.DataFrame, techtree: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Techtree rows replace ours; codes only we have are kept (courses not listed this semester).

    ``Term`` keeps the union of past and current offerings (the planner needs every term a course
    has run in); ``Latest Term`` is the techtree's current listing. Cross-listed codes
    ("ECE666/CSE517") change shape between semesters, so rows match on any shared code.
    """
    current = current.copy().fillna("")
    for column in DIRECTORY_COLUMNS:
        if column not in current.columns:
            current[column] = ""
    current["Source"] = current["Source"].replace("", "earlier directory")
    current = current.drop_duplicates("Course Code", keep="last")
    by_code: dict[str, dict] = {}
    for row in current.to_dict("records"):
        for code in expand_course_codes(row["Course Code"]) or [row["Course Code"]]:
            by_code.setdefault(code, row)

    merged_rows, matched, added, changed = [], set(), [], []
    for row in techtree.to_dict("records"):
        codes = expand_course_codes(row["Course Code"]) or [row["Course Code"]]
        before = next((by_code[c] for c in codes if c in by_code), None)
        row = dict(row)
        row["Latest Term"] = row["Term"]
        if before is None:
            added.append(row["Course Code"])
        else:
            matched.add(before["Course Code"])
            row["Term"] = ", ".join(_terms(f"{before['Term']} {row['Term']}"))
            diffs = [field for field in ("Credits", "Professors") if _clean(before[field]) != _clean(row[field])]
            if set(_terms(row["Latest Term"])) - set(_terms(before["Term"])):
                diffs.append(f"now also {row['Latest Term']}")
            if diffs:
                changed.append(f"{row['Course Code']}: {', '.join(diffs)}")
        merged_rows.append(row)
    kept = [r for r in current.to_dict("records") if r["Course Code"] not in matched]
    merged = pd.DataFrame(merged_rows + kept)
    merged = merged.reindex(columns=DIRECTORY_COLUMNS).fillna("")
    merged = merged.drop_duplicates("Course Code", keep="first").sort_values("Course Code").reset_index(drop=True)
    report = {"techtree_courses": len(techtree), "added": sorted(added),
              "kept_not_in_techtree": sorted(r["Course Code"] for r in kept), "changed": changed}
    return merged, report


# --------------------------------------------------------------------------- #
# Faculty research areas
# --------------------------------------------------------------------------- #
def _section_items(soup, title: str) -> list[str]:
    heading = next((h for h in soup.find_all("h2") if h.get_text(" ", strip=True).lower() == title.lower()), None)
    if heading is None:
        return []
    block = heading.find_next_sibling("div")
    if block is None:
        return []
    parts = [p.get_text(" ", strip=True) for p in block.find_all(["p", "li"])]
    if not parts:
        parts = re.split(r"[\n;]", block.get_text("\n", strip=True))
    items = []
    for part in parts:
        for piece in re.split(r";|\n", part):
            piece = EMAIL_RE.sub("", piece).strip(" ,.-")
            if 2 < len(piece) <= 120 and piece not in items:
                items.append(piece)
    return items


def parse_faculty_listing(html: str, base_url: str = FACULTY_URL) -> list[dict]:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    people = []
    for card in soup.select("div.facultycard"):
        if (card.get("type") or "regular") != "regular":
            continue
        link = card.select_one("h3 a")
        if not link or not link.get("href"):
            continue
        designation = _clean(card.select_one("h2").get_text(" ", strip=True) if card.select_one("h2") else "")
        departments = re.findall(r"\(([^)]*)\)", designation)
        people.append({
            "professor": _clean(link.get_text(" ", strip=True)),
            "designation": designation,
            "departments": departments[-1].replace(" ", "") if departments else "",
            "profile_url": urljoin(base_url, link["href"]),
        })
    return people


def parse_faculty_profile(html: str) -> dict:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    return {"research_interests": _section_items(soup, "Research Interests"),
            "labs": _section_items(soup, "Affiliated Centres & Labs")}


def fetch_faculty(fetcher: Fetcher, departments: set[str], limit: int | None) -> pd.DataFrame:
    people = parse_faculty_listing(fetcher.get(FACULTY_URL).text)
    if departments:
        people = [p for p in people if set(p["departments"].split(",")) & departments]
    if limit:
        people = people[:limit]
    rows = []
    for index, person in enumerate(people, 1):
        try:
            details = parse_faculty_profile(fetcher.get(person["profile_url"]).text)
        except (requests.RequestException, PermissionError) as error:
            print(f"  ! {person['profile_url']}: {error}")
            details = {"research_interests": [], "labs": []}
        rows.append({**person, "research_interests": "; ".join(details["research_interests"]),
                     "labs": "; ".join(details["labs"])})
        if index % 20 == 0:
            print(f"  {index}/{len(people)} faculty pages")
    return pd.DataFrame(rows, columns=FACULTY_COLUMNS).sort_values("professor").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Writing (shared with the pack builder)
# --------------------------------------------------------------------------- #
def leak_findings(frame: pd.DataFrame) -> list[str]:
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False)
    return scan_text(buffer.getvalue())


def apply_public_snapshots(pack: Path) -> list[dict]:
    """Merge data/public snapshots into a pack directory; returns manifest entries for new files."""
    entries = []
    techtree_path = PUBLIC_DIR / TECHTREE_FILE
    directory_path = pack / "course_directory.csv"
    if techtree_path.exists() and directory_path.exists():
        current = pd.read_csv(directory_path, dtype=str).fillna("")
        techtree = pd.read_csv(techtree_path, dtype=str).fillna("")
        merged, _ = merge_course_directory(current, techtree)
        merged.to_csv(directory_path, index=False)
    faculty_path = PUBLIC_DIR / FACULTY_FILE
    if faculty_path.exists():
        (pack / FACULTY_FILE).write_bytes(faculty_path.read_bytes())
        entries.append({"file": FACULTY_FILE, "tier": "A",
                        "description": "Public faculty research interests and labs (iiitd.ac.in profiles)."})
    return entries


def _update_manifest(pack: Path, entries: list[dict]) -> None:
    path = pack / "manifest.json"
    if not path.exists():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    files = {entry["file"]: entry for entry in manifest.get("files", [])}
    for entry in entries:
        files.setdefault(entry["file"], entry)
    for name, entry in files.items():
        if (pack / name).exists():
            entry["sha256"] = hashlib.sha256((pack / name).read_bytes()).hexdigest()
    manifest["files"] = list(files.values())
    manifest["public_data_refreshed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["techtree", "faculty"], help="refresh one source")
    parser.add_argument("--dry-run", action="store_true", help="fetch and report; write nothing")
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between requests (default 1)")
    parser.add_argument("--departments", default="CSE,ECE,CB,HCD,Math",
                        help="faculty departments to keep (comma-separated; empty = all)")
    parser.add_argument("--limit", type=int, help="max faculty profiles (testing)")
    args = parser.parse_args()

    fetcher = Fetcher(args.delay)
    snapshots: dict[str, pd.DataFrame] = {}
    if args.only in (None, "techtree"):
        print(f"Fetching {TECHTREE_URL}")
        techtree = parse_techtree(fetcher.get(TECHTREE_URL).json())
        current = pd.read_csv(PACK_DIR / "course_directory.csv", dtype=str).fillna("")
        _, report = merge_course_directory(current, techtree)
        print(f"  {report['techtree_courses']} courses; {len(report['added'])} new, "
              f"{len(report['changed'])} changed, {len(report['kept_not_in_techtree'])} kept from the earlier list")
        for line in (report["added"][:15] + report["changed"][:15]):
            print(f"    {line}")
        snapshots[TECHTREE_FILE] = techtree
    if args.only in (None, "faculty"):
        departments = {d.strip() for d in args.departments.split(",") if d.strip()}
        print(f"Fetching {FACULTY_URL} and profile pages ({args.delay:g}s apart)")
        faculty = fetch_faculty(fetcher, departments, args.limit)
        with_areas = int((faculty["research_interests"] != "").sum())
        print(f"  {len(faculty)} faculty, {with_areas} with research interests listed")
        snapshots[FACULTY_FILE] = faculty

    problems = {name: leak_findings(frame) for name, frame in snapshots.items()}
    problems = {name: found for name, found in problems.items() if found}
    if problems:
        print("LEAK CHECK FAILED; nothing written:", problems)
        return 1
    if args.dry_run:
        print("Dry run: nothing written.")
        return 0

    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    for name, frame in snapshots.items():
        frame.to_csv(PUBLIC_DIR / name, index=False)
    entries = apply_public_snapshots(PACK_DIR)
    _update_manifest(PACK_DIR, entries)
    print(f"Wrote {', '.join(snapshots)} to data/public/ and merged them into knowledge_pack/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
