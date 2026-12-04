import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.services.chromadb_store import chroma_regulation_store
from app.services.document_chunker import document_chunker


from app.services.knowledge_pack import pack_path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGULATION_CORPUS_PATH = pack_path("regulation_chunk_corpus.json")


def _normalize_string_list(values: Optional[List[Any]]) -> List[str]:
    if not isinstance(values, list):
        return []

    normalized: List[str] = []
    for value in values:
        value_str = str(value or "").strip()
        if value_str and value_str not in normalized:
            normalized.append(value_str)
    return normalized


def _normalize_optional_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    return bool(value)


def _normalize_query_context_filters(
    query_context: Optional[Dict[str, Any]],
    regulation_scopes: Optional[List[str]],
    source_names: Optional[List[str]],
    is_preloaded: Optional[bool],
) -> Dict[str, Any]:
    query_context = query_context or {}

    normalized_scopes = _normalize_string_list(regulation_scopes)
    if not normalized_scopes:
        normalized_scopes = _normalize_string_list(
            query_context.get("regulation_scopes", [])
        )

    normalized_sources = _normalize_string_list(source_names)

    normalized_is_preloaded = _normalize_optional_bool(is_preloaded)

    return {
        "regulation_scopes": normalized_scopes,
        "source_names": normalized_sources,
        "is_preloaded": normalized_is_preloaded,
    }


def _chunk_matches_filters(
    metadata: Dict[str, Any],
    regulation_scopes: List[str],
    source_names: List[str],
    is_preloaded: Optional[bool],
) -> bool:
    metadata = metadata or {}

    if source_names:
        source_value = str(metadata.get("source", "")).strip()
        if source_value not in source_names:
            return False

    if regulation_scopes:
        regulation_scope = str(metadata.get("regulation_scope", "")).strip()
        if regulation_scope not in regulation_scopes:
            return False

    if is_preloaded is not None:
        metadata_is_preloaded = _normalize_optional_bool(metadata.get("is_preloaded"))
        if metadata_is_preloaded is None or metadata_is_preloaded != is_preloaded:
            return False

    return True


def _deduplicate_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduplicated: List[Dict[str, Any]] = []
    seen_keys = set()

    for chunk in chunks:
        metadata = chunk.get("metadata", {}) or {}
        dedupe_key = (
            chunk.get("text", ""),
            metadata.get("source", ""),
            metadata.get("chunk_id", ""),
        )
        if dedupe_key in seen_keys:
            continue
        seen_keys.add(dedupe_key)
        deduplicated.append(chunk)

    return deduplicated


def _format_chunk_label(index: int, chunk: Dict[str, Any]) -> str:
    metadata = chunk.get("metadata", {}) or {}

    label_parts = [f"Regulation Chunk {index}"]

    source = str(metadata.get("source", "")).strip()
    if source:
        label_parts.append(f"Source: {source}")

    regulation_scope = str(metadata.get("regulation_scope", "")).strip()
    if regulation_scope:
        label_parts.append(f"Scope: {regulation_scope}")

    policy_type = str(metadata.get("policy_type", "")).strip()
    if policy_type:
        label_parts.append(f"Policy: {policy_type}")

    return " | ".join(label_parts)


def _load_regulation_corpus_documents() -> List[Dict[str, Any]]:
    if not REGULATION_CORPUS_PATH.exists():
        return []

    try:
        payload = json.loads(REGULATION_CORPUS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []

    documents = payload.get("documents", [])
    if not isinstance(documents, list):
        return []
    return [document for document in documents if isinstance(document, dict)]


def _tokenize_text(value: str) -> List[str]:
    normalized = str(value or "").lower()
    return re.findall(r"[a-z0-9]+", normalized)


def _compute_chunk_priority(
    query: str,
    chunk: Dict[str, Any],
) -> float:
    metadata = chunk.get("metadata", {}) or {}
    text = str(chunk.get("text", "") or "")
    section_heading = str(metadata.get("section_heading", "") or "")
    query_lower = query.lower()
    text_lower = text.lower()
    query_tokens = set(_tokenize_text(query))
    text_tokens = set(_tokenize_text(f"{section_heading} {text}"))

    token_overlap = len(query_tokens & text_tokens)
    lexical_score = float(token_overlap)
    distance = float(chunk.get("distance", 1.0) or 1.0)
    similarity_score = 1.0 / (1.0 + max(distance, 0.0))
    metadata_boost = 0.0

    if any(
        phrase in query_lower
        for phrase in [
            "mandatory",
            "compulsory",
            "must complete",
            "must take",
            "core course",
            "bucket",
            "regulation",
        ]
    ):
        if metadata.get("contains_requirement_keyword"):
            metadata_boost += 3.0
        if any(
            keyword in f"{section_heading} {text_lower}"
            for keyword in [
                "core courses",
                "bucket",
                "course work requirement",
                "graduation requirement",
            ]
        ):
            metadata_boost += 2.0
        if "bucket of core courses" in text_lower:
            metadata_boost += 4.0
        if "one course from each" in text_lower:
            metadata_boost += 2.5
        if metadata.get("unit_types") and "list_item" in str(metadata.get("unit_types")):
            metadata_boost += 1.5
        if len(re.findall(r"(?:^|\n)\s*(?:[a-z]\.|[ivxlcdm]+\.)\s+", text, flags=re.IGNORECASE)) >= 2:
            metadata_boost += 1.5
        if len(re.findall(r"\bcredits?\b", text_lower)) >= 2:
            metadata_boost += 2.0
        if any(
            title in text_lower
            for title in [
                "introduction to graduate algorithms",
                "machine learning",
                "introduction to graduate systems",
                "artificial intelligence",
                "statistical machine learning",
            ]
        ):
            metadata_boost += 3.0
        if not any(
            keyword in text_lower
            for keyword in [
                "bucket",
                "credits",
                "required to complete",
                "required to earn",
                "core courses",
            ]
        ):
            metadata_boost -= 3.0

    if any(term in query_lower for term in ["monsoon", "winter", "semester", "term"]):
        if metadata.get("contains_term_hint"):
            metadata_boost += 1.5

    if any(
        keyword in query_lower
        for keyword in ["course", "courses", "algorithm", "systems", "machine learning"]
    ):
        if metadata.get("contains_course_code"):
            metadata_boost += 1.0

    if any(keyword in text_lower for keyword in ["change history", "version", "deleted:", "changes made"]):
        metadata_boost -= 4.0

    return lexical_score * 2.5 + similarity_score + metadata_boost


def _retrieve_chunks_from_json_corpus(
    query: str,
    n_results: int,
    normalized_filters: Dict[str, Any],
) -> List[Dict[str, Any]]:
    candidate_chunks: List[Dict[str, Any]] = []
    for document in _load_regulation_corpus_documents():
        source_name = str(document.get("filename", "")).strip()
        metadata_defaults = {
            "source": source_name,
            "doc_type": document.get("doc_type", "regulation"),
            "regulation_scope": document.get("regulation_scope"),
            "program_scope": document.get("program_scope"),
            "policy_type": document.get("policy_type"),
            "is_preloaded": document.get("is_preloaded"),
            "document_label": document.get("document_label"),
            "chunking_strategy": document.get("chunking_strategy"),
        }

        for chunk in document.get("chunks", []):
            if not isinstance(chunk, dict):
                continue

            metadata = {**metadata_defaults}
            for key, value in chunk.items():
                if key == "text":
                    continue
                metadata[key] = value

            if not _chunk_matches_filters(
                metadata=metadata,
                regulation_scopes=normalized_filters["regulation_scopes"],
                source_names=normalized_filters["source_names"],
                is_preloaded=normalized_filters["is_preloaded"],
            ):
                continue

            candidate_chunks.append(
                {
                    "text": str(chunk.get("text", "") or "").strip(),
                    "metadata": metadata,
                    "distance": 1.0,
                }
            )

    candidate_chunks = _deduplicate_chunks(candidate_chunks)
    candidate_chunks = sorted(
        candidate_chunks,
        key=lambda chunk: _compute_chunk_priority(query, chunk),
        reverse=True,
    )
    return candidate_chunks[:n_results]


def retrieve_regulation_context(
    query: str,
    n_results: int = 4,
    query_context: Optional[Dict[str, Any]] = None,
    regulation_scopes: Optional[List[str]] = None,
    source_names: Optional[List[str]] = None,
    is_preloaded: Optional[bool] = None,
) -> Dict[str, Any]:
    query = (query or "").strip()
    if not query:
        return {
            "retrieved_chunks": [],
            "retrieved_context": "",
            "applied_filters": {
                "regulation_scopes": [],
                "source_names": [],
                "is_preloaded": None,
            },
        }

    n_results = max(int(n_results or 4), 1)

    normalized_filters = _normalize_query_context_filters(
        query_context=query_context,
        regulation_scopes=regulation_scopes,
        source_names=source_names,
        is_preloaded=is_preloaded,
    )

    retrieved_chunks: List[Dict[str, Any]] = []

    chroma_error = ""
    try:
        query_embedding = document_chunker.encode_texts([query]).tolist()

        # Over-fetch a little so post-filtering still has enough chunks.
        fetch_count = max(n_results * 5, 12)

        collection = chroma_regulation_store._ensure_collection()

        results = collection.query(
            query_embeddings=query_embedding,
            n_results=fetch_count,
            include=["documents", "metadatas", "distances"],
        )

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for doc, metadata, distance in zip(documents, metadatas, distances):
            metadata = metadata or {}

            if not _chunk_matches_filters(
                metadata=metadata,
                regulation_scopes=normalized_filters["regulation_scopes"],
                source_names=normalized_filters["source_names"],
                is_preloaded=normalized_filters["is_preloaded"],
            ):
                continue

            retrieved_chunks.append(
                {
                    "text": doc,
                    "metadata": metadata,
                    "distance": distance,
                }
            )
    except Exception as exc:
        chroma_error = str(exc)

    include_corpus = normalized_filters["is_preloaded"] is not False
    if include_corpus:
        retrieved_chunks.extend(
            _retrieve_chunks_from_json_corpus(
                query=query,
                n_results=max(n_results * 4, 12),
                normalized_filters=normalized_filters,
            )
        )

    retrieved_chunks = _deduplicate_chunks(retrieved_chunks)
    retrieved_chunks = sorted(
        retrieved_chunks,
        key=lambda chunk: _compute_chunk_priority(query, chunk),
        reverse=True,
    )[:n_results]

    retrieved_context = "\n\n".join(
        [
            f"[{_format_chunk_label(i + 1, chunk)}]\n{chunk['text']}"
            for i, chunk in enumerate(retrieved_chunks)
        ]
    )

    return {
        "retrieved_chunks": retrieved_chunks,
        "retrieved_context": retrieved_context,
        "applied_filters": normalized_filters,
        "retrieval_warning": chroma_error,
    }
