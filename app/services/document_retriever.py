from typing import Any, Dict, List, Optional

from app.services.chromadb_store import chroma_regulation_store
from app.services.document_chunker import document_chunker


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

    query_embedding = document_chunker.model.encode(
        [query],
        convert_to_numpy=True,
        show_progress_bar=False,
    ).tolist()

    # Over-fetch a little so post-filtering still has enough chunks.
    fetch_count = max(n_results * 5, 12)

    results = chroma_regulation_store.collection.query(
        query_embeddings=query_embedding,
        n_results=fetch_count,
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved_chunks: List[Dict[str, Any]] = []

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

    retrieved_chunks = _deduplicate_chunks(retrieved_chunks)[:n_results]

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
    }
