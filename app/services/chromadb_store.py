from typing import List, Dict, Any
import os
import chromadb
from chromadb.config import Settings
from app.services.document_chunker import document_chunker


class ChromaRegulationStore:
    def __init__(
        self,
        persist_path: str = "./chroma_db",
        collection_name: str = "regulations",
    ):
        self.persist_path = persist_path
        self.collection_name = collection_name

        os.makedirs(self.persist_path, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=self.persist_path,
            settings=Settings(anonymized_telemetry=False),
        )

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name
        )

    def _build_ids(self, source_name: str, chunks: List[Dict[str, Any]]) -> List[str]:
        clean_source = source_name.replace(" ", "_").replace("/", "_")
        return [f"{clean_source}_chunk_{chunk['chunk_id']}" for chunk in chunks]

    def store_regulation_chunks(
        self,
        chunks: List[Dict[str, Any]],
        source_name: str,
    ) -> Dict[str, Any]:
        if not chunks:
            return {"stored_count": 0, "collection_name": self.collection_name}

        ids = self._build_ids(source_name, chunks)
        documents = [chunk["text"] for chunk in chunks]

        metadatas = []
        for chunk in chunks:
            metadatas.append(
                {
                    "source": chunk.get("source", source_name),
                    "chunk_id": int(chunk.get("chunk_id", 0)),
                    "start_unit": int(chunk.get("start_unit", 0)),
                    "end_unit": int(chunk.get("end_unit", 0)),
                }
            )

        embeddings = document_chunker.model.encode(
            documents,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).tolist()

        # remove older versions of the same ids if re-uploaded
        try:
            self.collection.delete(ids=ids)
        except Exception:
            pass

        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        return {
            "stored_count": len(ids),
            "collection_name": self.collection_name,
            "source_name": source_name,
        }


chroma_regulation_store = ChromaRegulationStore()