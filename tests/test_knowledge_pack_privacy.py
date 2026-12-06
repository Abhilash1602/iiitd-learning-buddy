"""The committed knowledge pack must never contain student-level data."""

import json
from pathlib import Path

import pandas as pd
import pytest

from app.services.privacy_checks import scan_directory, scan_text

PACK = Path(__file__).resolve().parents[1] / "knowledge_pack"
pytestmark = pytest.mark.skipif(not (PACK / "manifest.json").exists(), reason="no knowledge pack built")


def test_pack_has_no_identifiers():
    assert scan_directory(PACK) == {}


def test_public_snapshots_have_no_identifiers():
    public = PACK.parent / "data" / "public"
    if public.exists():
        assert scan_directory(public) == {}


def test_trajectory_stats_ship_only_bands_and_rounded_rates():
    stats = json.loads((PACK / "trajectory_stats.json").read_text(encoding="utf-8"))
    for band in stats["cgpa_bands"]:
        assert "count" not in band and "students" not in band
        if band.get("rate") is not None:
            assert round(band["rate"] * 10) == band["rate"] * 10 and 0.1 <= band["rate"] <= 0.9


def test_manifest_declares_k_and_hashes():
    manifest = json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["k_anonymity"] >= 5
    for entry in manifest["files"]:
        assert (PACK / entry["file"]).exists(), entry["file"]
        assert len(entry["sha256"]) == 64


def test_no_student_level_files_shipped():
    forbidden = {"master_grades.csv", "master_resumes.csv", "master_resumes.json",
                 "placements_review.csv", "grade_list.csv", "id_mappings.json"}
    shipped = {p.name for p in PACK.rglob("*")}
    assert not forbidden & shipped


def test_aggregates_use_bands_not_counts():
    k = json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))["k_anonymity"]
    stats = pd.read_csv(PACK / "company_placement_stats.csv")
    assert set(stats.columns) == {"company_name", "offers_band", "meets_k"}
    assert "offers" not in stats.columns
    pairs = pd.read_csv(PACK / "course_coenrollment.csv")
    assert not pairs.empty and (pairs.students_band != f"<{k}").all()


def test_scanner_catches_identifiers():
    assert scan_text("roll MT99901 placed")
    assert scan_text("id Student_3219C048F016F723")
    assert scan_text(r"C:\Users\someone\file")
    assert scan_text("mail x.y@iiitd.ac.in")
    assert scan_text("Alice Wonderland got A", ["alice wonderland"])
    assert not scan_text("CSE543 Machine Learning, Monsoon")
