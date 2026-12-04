from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List

import numpy as np

try:
    import faiss  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    faiss = None

from app.services.document_chunker import document_chunker
from app.services.data_normalizer import has_word


def _normalize_text(value: Any) -> str:
    return str(value or "").strip()


def _normalize_course_code(value: Any) -> str:
    return re.sub(r"[\s\-/]+", "", _normalize_text(value)).upper()


def _normalize_term(value: Any) -> str:
    lowered = _normalize_text(value).lower()
    if "monsoon" in lowered:
        return "Monsoon"
    if "winter" in lowered:
        return "Winter"
    if "summer" in lowered:
        return "Summer"
    return _normalize_text(value)


def _normalize_query_tokens(value: str) -> List[str]:
    normalized = re.sub(r"[^a-z0-9\s]+", " ", _normalize_text(value).lower())
    return [token for token in normalized.split() if token]


def _cosine_similarity_matrix(matrix: np.ndarray, query_vector: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.zeros((0,), dtype=np.float32)
    return matrix @ query_vector


class CourseFaissRetriever:
    def __init__(self) -> None:
        self._cache_key = ""
        self._rows: List[Dict[str, Any]] = []
        self._texts: List[str] = []
        self._normalized_embeddings = np.zeros((0, 0), dtype=np.float32)
        self._faiss_index: Any = None

    def _build_bucket_lookup(
        self,
        academic_rule_context: Dict[str, Any] | None,
    ) -> Dict[str, List[str]]:
        bucket_lookup: Dict[str, List[str]] = {}
        if not isinstance(academic_rule_context, dict):
            return bucket_lookup

        for row in academic_rule_context.get("bucket_course_matches", []) or []:
            if not isinstance(row, dict):
                continue
            course_code = _normalize_course_code(row.get("course_code"))
            bucket_code = _normalize_text(row.get("bucket_code"))
            if not course_code or not bucket_code:
                continue
            bucket_lookup.setdefault(course_code, [])
            if bucket_code not in bucket_lookup[course_code]:
                bucket_lookup[course_code].append(bucket_code)

        for row in academic_rule_context.get("mandatory_courses_for_term", []) or []:
            if not isinstance(row, dict):
                continue
            course_code = _normalize_course_code(row.get("course_code"))
            bucket_code = _normalize_text(row.get("bucket_code"))
            if not course_code:
                continue
            bucket_lookup.setdefault(course_code, [])
            if bucket_code and bucket_code not in bucket_lookup[course_code]:
                bucket_lookup[course_code].append(bucket_code)

        return bucket_lookup

    def _build_course_text(
        self,
        row: Dict[str, Any],
        bucket_lookup: Dict[str, List[str]],
    ) -> str:
        course_code = _normalize_course_code(row.get("course_code"))
        parts = [
            course_code,
            _normalize_text(row.get("course_name")),
            _normalize_text(row.get("course_acronym")),
            _normalize_term(row.get("term")),
            _normalize_text(row.get("prerequisites_text")),
            _normalize_text(row.get("preferable_prerequisites_text")),
            " ".join(
                _normalize_text(item)
                for item in row.get("professors", [])
                if _normalize_text(item)
            ),
            " ".join(bucket_lookup.get(course_code, [])),
        ]
        return " | ".join(part for part in parts if part)

    def _build_cache_key(
        self,
        course_rows: List[Dict[str, Any]],
        bucket_lookup: Dict[str, List[str]],
    ) -> str:
        payload = []
        for row in course_rows:
            course_code = _normalize_course_code(row.get("course_code"))
            payload.append(
                "||".join(
                    [
                        course_code,
                        _normalize_text(row.get("course_name")),
                        _normalize_text(row.get("course_acronym")),
                        _normalize_term(row.get("term")),
                        ",".join(bucket_lookup.get(course_code, [])),
                    ]
                )
            )
        return hashlib.sha1("\n".join(payload).encode("utf-8")).hexdigest()

    def _prepare_rows(
        self,
        course_rows: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        deduped_rows: List[Dict[str, Any]] = []
        seen_codes = set()

        for row in course_rows:
            if not isinstance(row, dict):
                continue

            course_code = _normalize_course_code(row.get("course_code"))
            course_name = _normalize_text(row.get("course_name"))
            if not course_code and not course_name:
                continue

            dedupe_key = course_code or course_name.lower()
            if dedupe_key in seen_codes:
                continue

            seen_codes.add(dedupe_key)
            deduped_rows.append(
                {
                    **row,
                    "course_code": course_code,
                    "course_name": course_name,
                    "course_acronym": _normalize_text(row.get("course_acronym")),
                    "term": _normalize_term(row.get("term")),
                    "credits": row.get("credits"),
                    "prerequisites_text": _normalize_text(
                        row.get("prerequisites_text")
                    ),
                    "preferable_prerequisites_text": _normalize_text(
                        row.get("preferable_prerequisites_text")
                    ),
                    "professors": [
                        _normalize_text(item)
                        for item in row.get("professors", [])
                        if _normalize_text(item)
                    ],
                }
            )

        return deduped_rows

    def _ensure_index(
        self,
        course_rows: List[Dict[str, Any]],
        academic_rule_context: Dict[str, Any] | None,
    ) -> None:
        prepared_rows = self._prepare_rows(course_rows)
        bucket_lookup = self._build_bucket_lookup(academic_rule_context)
        cache_key = self._build_cache_key(prepared_rows, bucket_lookup)

        if cache_key == self._cache_key and len(prepared_rows) == len(self._rows):
            return

        texts = [self._build_course_text(row, bucket_lookup) for row in prepared_rows]
        embeddings = document_chunker.encode_texts(texts).astype(np.float32)

        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        normalized_embeddings = embeddings / norms

        self._cache_key = cache_key
        self._rows = prepared_rows
        self._texts = texts
        self._normalized_embeddings = normalized_embeddings
        self._faiss_index = None

        if faiss is not None and normalized_embeddings.size:
            index = faiss.IndexFlatIP(normalized_embeddings.shape[1])
            index.add(normalized_embeddings)
            self._faiss_index = index

    def _lexical_boost(
        self,
        query: str,
        row: Dict[str, Any],
        requested_term: str,
    ) -> float:
        query_tokens = set(_normalize_query_tokens(query))
        course_tokens = set(
            _normalize_query_tokens(
                " ".join(
                    [
                        _normalize_text(row.get("course_code")),
                        _normalize_text(row.get("course_name")),
                        _normalize_text(row.get("course_acronym")),
                    ]
                )
            )
        )

        overlap = len(query_tokens & course_tokens)
        boost = overlap * 0.05

        if requested_term and requested_term != "unknown":
            row_term = _normalize_term(row.get("term")).lower()
            if requested_term.lower() in row_term:
                boost += 0.08

        query_lower = _normalize_text(query).lower()
        if (
            has_word(query_lower, "ai")
            or "machine learning" in query_lower
            or "ml" in query_lower
        ) and any(
            token in course_tokens
            for token in ["ai", "artificial", "intelligence", "machine", "learning"]
        ):
            boost += 0.05

        if "systems" in query_lower and "systems" in course_tokens:
            boost += 0.05

        if "algorithm" in query_lower and (
            "algorithm" in course_tokens or "algorithms" in course_tokens
        ):
            boost += 0.05

        return boost

    def search_courses(
        self,
        query: str,
        course_rows: List[Dict[str, Any]],
        academic_rule_context: Dict[str, Any] | None = None,
        top_k: int = 8,
        program_scope: str = "",
        requested_term: str = "",
    ) -> List[Dict[str, Any]]:
        if not _normalize_text(query):
            return []

        self._ensure_index(course_rows=course_rows, academic_rule_context=academic_rule_context)
        if not self._rows:
            return []

        query_embedding = document_chunker.encode_texts([query]).astype(np.float32)[0]
        query_norm = np.linalg.norm(query_embedding)
        if query_norm == 0:
            return []
        normalized_query = query_embedding / query_norm

        if self._faiss_index is not None:
            k = min(max(top_k * 3, 8), len(self._rows))
            similarities, indices = self._faiss_index.search(
                np.expand_dims(normalized_query, axis=0),
                k,
            )
            score_pairs = list(zip(indices[0].tolist(), similarities[0].tolist()))
        else:
            similarities = _cosine_similarity_matrix(
                self._normalized_embeddings,
                normalized_query,
            )
            ranked_indices = np.argsort(similarities)[::-1][: min(max(top_k * 3, 8), len(self._rows))]
            score_pairs = [
                (int(index), float(similarities[index])) for index in ranked_indices
            ]

        results: List[Dict[str, Any]] = []
        seen_codes = set()
        normalized_program_scope = _normalize_text(program_scope)

        for index, score in score_pairs:
            if index < 0 or index >= len(self._rows):
                continue

            row = self._rows[index]
            course_code = _normalize_course_code(row.get("course_code"))
            if not course_code or course_code in seen_codes:
                continue

            total_score = float(score) + self._lexical_boost(
                query=query,
                row=row,
                requested_term=requested_term,
            )

            seen_codes.add(course_code)
            results.append(
                {
                    "course_code": course_code,
                    "course_name": _normalize_text(row.get("course_name")),
                    "course_acronym": _normalize_text(row.get("course_acronym")),
                    "term": _normalize_term(row.get("term")),
                    "credits": row.get("credits"),
                    "program_scope": normalized_program_scope,
                    "relevance_score": round(total_score, 4),
                    "source": "course_faiss_retriever",
                }
            )

            if len(results) >= top_k:
                break

        return results


course_faiss_retriever = CourseFaissRetriever()
