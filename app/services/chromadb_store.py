from typing import Any, Dict, List, Optional
import os

import chromadb
from chromadb.config import Settings

from app.core.config import settings
from app.services.document_chunker import document_chunker
from app.services.embeddings import embedding_signature


class ChromaRegulationStore:
    def __init__(
        self,
        persist_path: str | None = None,
        collection_name: str = "regulations",
    ):
        self.persist_path = str(persist_path or settings.CHROMA_DIR)
        # One collection per embedding model: vectors of different models never mix.
        signature = embedding_signature()
        self.collection_name = f"{collection_name}__{signature}" if signature else collection_name

        self.client = None
        self.collection = None

    def _ensure_collection(self):
        if self.collection is not None:
            return self.collection

        os.makedirs(self.persist_path, exist_ok=True)

        if self.client is None:
            self.client = chromadb.PersistentClient(
                path=self.persist_path,
                settings=Settings(anonymized_telemetry=False),
            )

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name
        )
        return self.collection

    def _sanitize_source_name(self, source_name: str) -> str:
        return (source_name or "regulation").replace(" ", "_").replace("/", "_")

    def _build_ids(self, source_name: str, chunks: List[Dict[str, Any]]) -> List[str]:
        clean_source = self._sanitize_source_name(source_name)
        return [f"{clean_source}_chunk_{chunk['chunk_id']}" for chunk in chunks]

    def _normalize_optional_bool(self, value: Any) -> Optional[bool]:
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

    def _build_chunk_metadata(
        self,
        chunk: Dict[str, Any],
        source_name: str,
        doc_type: str,
        regulation_scope: Optional[str],
        program_scope: Optional[str],
        policy_type: Optional[str],
        is_preloaded: Optional[bool],
        extra_metadata: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        metadata: Dict[str, Any] = {
            "source": chunk.get("source", source_name),
            "chunk_id": int(chunk.get("chunk_id", 0)),
            "start_unit": int(chunk.get("start_unit", 0)),
            "end_unit": int(chunk.get("end_unit", 0)),
            "doc_type": doc_type or "regulation",
        }

        for key, value in chunk.items():
            if key in {"text", "source", "chunk_id", "start_unit", "end_unit"}:
                continue
            if value is None:
                continue
            if isinstance(value, (str, int, float, bool)):
                metadata[key] = value
            elif isinstance(value, (list, tuple)):
                if all(isinstance(item, (str, int, float, bool)) for item in value):
                    metadata[key] = " | ".join(str(item) for item in value)
            else:
                metadata[key] = str(value)

        if regulation_scope:
            metadata["regulation_scope"] = regulation_scope

        if program_scope:
            metadata["program_scope"] = program_scope

        if policy_type:
            metadata["policy_type"] = policy_type

        normalized_is_preloaded = self._normalize_optional_bool(is_preloaded)
        if normalized_is_preloaded is not None:
            metadata["is_preloaded"] = normalized_is_preloaded

        if extra_metadata:
            for key, value in extra_metadata.items():
                if value is None:
                    continue

                if isinstance(value, (str, int, float, bool)):
                    metadata[key] = value
                else:
                    metadata[key] = str(value)

        return metadata

    def _delete_existing_source_records(self, source_name: str) -> None:
        collection = self._ensure_collection()
        try:
            existing = collection.get(where={"source": source_name}, include=[])
            existing_ids = existing.get("ids", []) if isinstance(existing, dict) else []
            if existing_ids:
                collection.delete(ids=existing_ids)
        except Exception:
            pass

    def store_regulation_chunks(
        self,
        chunks: List[Dict[str, Any]],
        source_name: str,
        doc_type: str = "regulation",
        regulation_scope: Optional[str] = None,
        program_scope: Optional[str] = None,
        policy_type: Optional[str] = None,
        is_preloaded: Optional[bool] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not chunks:
            return {
                "stored_count": 0,
                "collection_name": self.collection_name,
                "source_name": source_name,
                "doc_type": doc_type,
                "regulation_scope": regulation_scope,
                "program_scope": program_scope,
                "policy_type": policy_type,
                "is_preloaded": self._normalize_optional_bool(is_preloaded),
            }

        ids = self._build_ids(source_name, chunks)
        documents = [chunk["text"] for chunk in chunks]

        metadatas = []
        for chunk in chunks:
            metadatas.append(
                self._build_chunk_metadata(
                    chunk=chunk,
                    source_name=source_name,
                    doc_type=doc_type,
                    regulation_scope=regulation_scope,
                    program_scope=program_scope,
                    policy_type=policy_type,
                    is_preloaded=is_preloaded,
                    extra_metadata=extra_metadata,
                )
            )

        embeddings = document_chunker.encode_texts(documents).tolist()
        collection = self._ensure_collection()

        self._delete_existing_source_records(source_name)

        collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        return {
            "stored_count": len(ids),
            "collection_name": self.collection_name,
            "source_name": source_name,
            "doc_type": doc_type,
            "regulation_scope": regulation_scope,
            "program_scope": program_scope,
            "policy_type": policy_type,
            "is_preloaded": self._normalize_optional_bool(is_preloaded),
        }

    def store_regulation_documents(
        self,
        document_entries: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        results: List[Dict[str, Any]] = []
        total_stored_count = 0

        for entry in document_entries:
            if not isinstance(entry, dict):
                continue

            store_result = self.store_regulation_chunks(
                chunks=entry.get("chunks", []),
                source_name=entry.get("source_name", "regulation.pdf"),
                doc_type=entry.get("doc_type", "regulation"),
                regulation_scope=entry.get("regulation_scope"),
                program_scope=entry.get("program_scope"),
                policy_type=entry.get("policy_type"),
                is_preloaded=entry.get("is_preloaded"),
                extra_metadata=entry.get("extra_metadata"),
            )
            results.append(store_result)
            total_stored_count += int(store_result.get("stored_count", 0))

        return {
            "stored_count": total_stored_count,
            "document_count": len(results),
            "collection_name": self.collection_name,
            "documents": results,
        }


chroma_regulation_store = ChromaRegulationStore()
