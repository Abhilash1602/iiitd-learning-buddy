from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.services.chromadb_store import chroma_regulation_store
from app.services.document_chunker import document_chunker
from app.services.document_extractor import (
    extract_pdf_text,
    extract_pdf_text_with_ocr,
    is_text_bad,
)
from app.services.data_normalizer import has_word

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REGULATION_DIR = PROJECT_ROOT / "data" / "raw" / "regulations"
REPORT_PATH = PROJECT_ROOT / "data" / "processed" / "regulation_ingestion_report.json"
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "regulation_chunk_corpus.json"


REGULATION_SPECS: List[Dict[str, Any]] = [
    {
        "label": "M.Tech Research Travel Assistance",
        "match_any": [
            "travel financial assistance for m.tech research cse",
            "travel_financial assistance for m.tech (research) cse",
            "travel",
            "research",
            "financial assistance",
        ],
        "regulation_scope": "MTECH_RESEARCH_TRAVEL_ASSISTANCE",
        "program_scope": "MTECH_RESEARCH_CSE",
        "policy_type": "research_funding",
    },
    {
        "label": "TA Policy PG",
        "match_any": [
            "ta performance attendance policy ug pg",
            "ta performance",
            "attendance policy",
            "ta policy",
        ],
        "regulation_scope": "TA_POLICY_PG",
        "program_scope": None,
        "policy_type": "ta_policy",
    },
    {
        "label": "Internship Guidelines CSE",
        "match_any": [
            "internship",
            "oopd",
            "industrial",
        ],
        "regulation_scope": "INTERNSHIP_GUIDELINES_CSE_2024",
        "program_scope": None,
        "policy_type": "internship_policy",
    },
    {
        "label": "M.Tech CSE AI Regulation",
        "match_any": [
            "cs ai regulation",
            "cs & ai regulation",
            "cse ai regulation",
            "ai specialization",
            "m.tech cs ai",
            "mtech cs ai",
        ],
        "regulation_scope": "MTECH_CSE_AI",
        "program_scope": "CSE_AI",
        "policy_type": "program_regulation",
    },
    {
        "label": "M.Tech CSE General Regulation",
        "match_any": [
            "m.tech cse regulations",
            "mtech cse regulations",
            "cse regulations updated",
            "m.tech cse regulations updated",
            "mtech cse regulation",
        ],
        "regulation_scope": "MTECH_CSE_GEN",
        "program_scope": "CSE_GEN",
        "policy_type": "program_regulation",
    },
]


def _normalize_filename(filename: str) -> str:
    value = str(filename or "").strip().lower()
    for ch in ("_", "-", "(", ")", ".", ","):
        value = value.replace(ch, " ")
    return " ".join(value.split())


def _infer_regulation_metadata(filename: str) -> Dict[str, Any]:
    normalized = _normalize_filename(filename)

    for spec in REGULATION_SPECS:
        patterns = spec.get("match_any", [])
        if all(pattern in normalized for pattern in _normalize_patterns(patterns)):
            return {
                "doc_type": "regulation",
                "label": spec["label"],
                "regulation_scope": spec["regulation_scope"],
                "program_scope": spec["program_scope"],
                "policy_type": spec["policy_type"],
                "is_preloaded": True,
            }

    # Fallback heuristic if exact registry match is not found.
    if has_word(normalized, "ai") and "regulation" in normalized:
        return {
            "doc_type": "regulation",
            "label": "Unknown AI Regulation",
            "regulation_scope": "MTECH_CSE_AI",
            "program_scope": "CSE_AI",
            "policy_type": "program_regulation",
            "is_preloaded": True,
        }

    if "travel" in normalized and "research" in normalized:
        return {
            "doc_type": "regulation",
            "label": "Unknown Research Travel Policy",
            "regulation_scope": "MTECH_RESEARCH_TRAVEL_ASSISTANCE",
            "program_scope": "MTECH_RESEARCH_CSE",
            "policy_type": "research_funding",
            "is_preloaded": True,
        }

    if has_word(normalized, "ta") and "policy" in normalized:
        return {
            "doc_type": "regulation",
            "label": "Unknown TA Policy",
            "regulation_scope": "TA_POLICY_PG",
            "program_scope": None,
            "policy_type": "ta_policy",
            "is_preloaded": True,
        }

    if "internship" in normalized:
        return {
            "doc_type": "regulation",
            "label": "Unknown Internship Policy",
            "regulation_scope": "INTERNSHIP_GUIDELINES_CSE_2024",
            "program_scope": None,
            "policy_type": "internship_policy",
            "is_preloaded": True,
        }

    if "regulation" in normalized and "cse" in normalized:
        return {
            "doc_type": "regulation",
            "label": "Unknown CSE Regulation",
            "regulation_scope": "MTECH_CSE_GEN",
            "program_scope": "CSE_GEN",
            "policy_type": "program_regulation",
            "is_preloaded": True,
        }

    return {
        "doc_type": "regulation",
        "label": "Unclassified Regulation Document",
        "regulation_scope": None,
        "program_scope": None,
        "policy_type": None,
        "is_preloaded": True,
    }


def _normalize_patterns(patterns: List[str]) -> List[str]:
    normalized: List[str] = []
    for pattern in patterns:
        normalized.append(_normalize_filename(pattern))
    return normalized


def _extract_best_text(pdf_path: Path) -> Tuple[str, str]:
    file_bytes = pdf_path.read_bytes()

    raw_text = extract_pdf_text(file_bytes)
    extraction_method = "pdf_reader"

    if is_text_bad(raw_text):
        raw_text = extract_pdf_text_with_ocr(file_bytes)
        extraction_method = "ocr"

    return raw_text.strip(), extraction_method


def _list_pdf_files(source_dir: Path) -> List[Path]:
    if not source_dir.exists():
        return []

    return sorted(
        [
            path
            for path in source_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf"
        ],
        key=lambda path: path.name.lower(),
    )


def _ingest_single_pdf(pdf_path: Path) -> Dict[str, Any]:
    filename = pdf_path.name
    inferred_metadata = _infer_regulation_metadata(filename)

    raw_text, extraction_method = _extract_best_text(pdf_path)

    if not raw_text:
        return {
            "filename": filename,
            "status": "skipped",
            "reason": "empty_text_after_extraction",
            "extraction_method": extraction_method,
            "stored_count": 0,
        }

    chunks = document_chunker.chunk_regulation_text(
        text=raw_text,
        source_name=filename,
    )

    corpus_entry = {
        "filename": filename,
        "document_label": inferred_metadata["label"],
        "doc_type": inferred_metadata["doc_type"],
        "regulation_scope": inferred_metadata["regulation_scope"],
        "program_scope": inferred_metadata["program_scope"],
        "policy_type": inferred_metadata["policy_type"],
        "is_preloaded": True,
        "extraction_method": extraction_method,
        "ingest_path": str(pdf_path),
        "chunking_strategy": "regulation_v2",
        "chunks": chunks,
    }

    store_info: Dict[str, Any] = {}
    store_status = "stored"
    store_error = ""
    try:
        store_info = chroma_regulation_store.store_regulation_chunks(
            chunks=chunks,
            source_name=filename,
            doc_type=inferred_metadata["doc_type"],
            regulation_scope=inferred_metadata["regulation_scope"],
            program_scope=inferred_metadata["program_scope"],
            policy_type=inferred_metadata["policy_type"],
            is_preloaded=True,
            extra_metadata={
                "extraction_method": extraction_method,
                "ingest_path": str(pdf_path),
                "upload_source": "preloaded_script",
                "document_label": inferred_metadata["label"],
                "chunking_strategy": "regulation_v2",
            },
        )
    except Exception as exc:
        store_status = "store_failed"
        store_error = str(exc)

    return {
        "filename": filename,
        "status": "processed",
        "chunk_count": len(chunks),
        "chunking_strategy": "regulation_v2",
        "stored_count": int(store_info.get("stored_count", 0)),
        "store_status": store_status,
        "store_error": store_error,
        "collection_name": store_info.get("collection_name"),
        "source_name": store_info.get("source_name", filename),
        "regulation_scope": inferred_metadata["regulation_scope"],
        "program_scope": inferred_metadata["program_scope"],
        "policy_type": inferred_metadata["policy_type"],
        "extraction_method": extraction_method,
        "corpus_entry": corpus_entry,
    }


def _write_report(report: Dict[str, Any]) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _write_corpus(corpus_entries: List[Dict[str, Any]]) -> None:
    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CORPUS_PATH.write_text(
        json.dumps(
            {
                "document_count": len(corpus_entries),
                "documents": corpus_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preload regulation PDFs into Chroma with scoped metadata."
    )
    parser.add_argument(
        "--source-dir",
        default=str(DEFAULT_REGULATION_DIR),
        help="Directory containing regulation PDFs.",
    )
    args = parser.parse_args()

    source_dir = Path(args.source_dir)

    if not source_dir.exists():
        print(f"[ERROR] Source directory does not exist: {source_dir}")
        print(
            "Create the directory or pass --source-dir pointing to your regulation PDFs."
        )
        return

    pdf_files = _list_pdf_files(source_dir)

    if not pdf_files:
        print(f"[ERROR] No PDF files found in: {source_dir}")
        return

    print(f"Found {len(pdf_files)} regulation PDF(s) in {source_dir}")
    print("Starting ingestion...\n")

    results: List[Dict[str, Any]] = []
    total_stored_count = 0
    corpus_entries: List[Dict[str, Any]] = []

    for pdf_path in pdf_files:
        print(f"Ingesting: {pdf_path.name}")
        try:
            result = _ingest_single_pdf(pdf_path)
        except Exception as exc:
            result = {
                "filename": pdf_path.name,
                "status": "failed",
                "reason": str(exc),
                "stored_count": 0,
            }

        corpus_entry = result.get("corpus_entry")
        if isinstance(corpus_entry, dict):
            corpus_entries.append(corpus_entry)
        results.append({key: value for key, value in result.items() if key != "corpus_entry"})
        total_stored_count += int(result.get("stored_count", 0))

        if result["status"] == "processed":
            print(
                f"  [OK] stored_count={result.get('stored_count', 0)} "
                f"store_status={result.get('store_status')} "
                f"scope={result.get('regulation_scope')} "
                f"policy={result.get('policy_type')}"
            )
        else:
            print(
                f"  [SKIP/FAIL] status={result.get('status')} "
                f"reason={result.get('reason', 'unknown')}"
            )

    report = {
        "source_dir": str(source_dir),
        "document_count": len(pdf_files),
        "total_stored_count": total_stored_count,
        "total_corpus_chunk_count": sum(
            len(entry.get("chunks", [])) for entry in corpus_entries
        ),
        "corpus_path": str(CORPUS_PATH),
        "results": results,
    }

    _write_corpus(corpus_entries)
    _write_report(report)

    print("\nIngestion complete.")
    print(f"Total stored chunks: {total_stored_count}")
    print(f"Report written to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
