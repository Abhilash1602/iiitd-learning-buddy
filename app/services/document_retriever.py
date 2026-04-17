from typing import Dict, Any, List

from app.services.chromadb_store import chroma_regulation_store
from app.services.document_chunker import document_chunker


def retrieve_regulation_context(query: str, n_results: int = 4) -> Dict[str, Any]:
    query = (query or "").strip()
    if not query:
        return {
            "retrieved_chunks": [],
            "retrieved_context": ""
        }

    query_embedding = document_chunker.model.encode(
        [query],
        convert_to_numpy=True,
        show_progress_bar=False
    ).tolist()

    results = chroma_regulation_store.collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved_chunks: List[Dict[str, Any]] = []

    for doc, metadata, distance in zip(documents, metadatas, distances):
        retrieved_chunks.append(
            {
                "text": doc,
                "metadata": metadata or {},
                "distance": distance
            }
        )

    retrieved_context = "\n\n".join(
        [
            f"[Regulation Chunk {i+1}]\n{chunk['text']}"
            for i, chunk in enumerate(retrieved_chunks)
        ]
    )

    return {
        "retrieved_chunks": retrieved_chunks,
        "retrieved_context": retrieved_context
    }