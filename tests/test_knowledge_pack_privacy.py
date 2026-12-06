"""The committed knowledge pack must never contain student-level data."""

import json
from pathlib import Path

import pandas as pd
import pytest

from app.services import knowledge_pack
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
    stats = json.loads(knowledge_pack.pack_path("trajectory_stats.json").read_text(encoding="utf-8"))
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
    stats = pd.read_csv(knowledge_pack.pack_path("company_placement_stats.csv"))
    assert set(stats.columns) == {"company_name", "offers_band", "meets_k"}
    assert "offers" not in stats.columns
    pairs = pd.read_csv(knowledge_pack.pack_path("course_coenrollment.csv"))
    assert not pairs.empty and (pairs.students_band != f"<{k}").all()


def test_scanner_catches_identifiers():
    assert scan_text("roll MT99901 placed")
    assert scan_text("id Student_3219C048F016F723")
    assert scan_text(r"C:\Users\someone\file")
    assert scan_text("mail x.y@iiitd.ac.in")
    assert scan_text("Alice Wonderland got A", ["alice wonderland"])
    assert not scan_text("CSE543 Machine Learning, Monsoon")


def test_institutional_files_are_never_committed():
    """Files derived from IIITD records live only in the gitignored private/ folder."""
    ignored = (PACK.parent / ".gitignore").read_text(encoding="utf-8")
    assert "knowledge_pack/private/" in ignored
    manifest = json.loads((PACK / "manifest.json").read_text(encoding="utf-8"))
    listed = {entry["file"] for entry in manifest["files"]}
    assert not listed & set(knowledge_pack.PRIVATE_FILES)
    for name in knowledge_pack.PRIVATE_FILES:
        assert not (PACK / name).exists(), f"{name} must be in private/, not the committed pack"


def test_every_private_file_has_a_synthetic_sample():
    for name in knowledge_pack.PRIVATE_FILES:
        assert (PACK / knowledge_pack.SAMPLE_SUBDIR / name).exists(), name
    sample = json.loads((PACK / "sample" / "trajectory_stats.json").read_text(encoding="utf-8"))
    assert sample["synthetic"] is True


def test_reader_prefers_private_then_falls_back_to_sample(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    (tmp_path / "sample").mkdir()
    (tmp_path / "sample" / "grades_review.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    monkeypatch.setattr(knowledge_pack, "data_dir", lambda: tmp_path)
    assert knowledge_pack.pack_path("grades_review.csv").parent.name == "sample"
    assert knowledge_pack.data_source() == "sample"
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "grades_review.csv").write_text("x,y\n3,4\n", encoding="utf-8")
    assert knowledge_pack.pack_path("grades_review.csv").parent.name == "private"
    assert knowledge_pack.data_source() == "private"
