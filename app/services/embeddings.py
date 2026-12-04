"""Text embeddings behind one function, so the Docker image needs no torch.

EMBEDDING_PROVIDER=ollama (default)       Ollama /api/embed, e.g. embeddinggemma or qwen3-embedding:0.6b
EMBEDDING_PROVIDER=sentence_transformers  local sentence-transformers (pip install -r requirements-ml.txt)

Vectors from different models are not comparable, so the Chroma collection
name includes the embedding model (see ``embedding_signature``).
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Sequence

import numpy as np
import requests

from app.core.config import settings

logger = logging.getLogger(__name__)

DEFAULT_MODELS = {
    "ollama": "embeddinggemma",
    "sentence_transformers": "sentence-transformers/all-MiniLM-L6-v2",
}
OLLAMA_BATCH = 32


class EmbeddingError(RuntimeError):
    pass


def provider() -> str:
    return (settings.EMBEDDING_PROVIDER or "ollama").lower()


def model_name() -> str:
    return settings.EMBEDDING_MODEL or DEFAULT_MODELS.get(provider(), DEFAULT_MODELS["ollama"])


def embedding_signature() -> str:
    """Short, collection-name-safe id of the active embedding model."""
    if provider() == "sentence_transformers" and model_name() == DEFAULT_MODELS["sentence_transformers"]:
        return ""  # keeps the original "regulations" collection working
    return re.sub(r"[^a-z0-9]+", "_", f"{provider()}_{model_name()}".lower()).strip("_")[:40]


@lru_cache(maxsize=1)
def _sentence_transformer(name: str):
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as error:  # pragma: no cover - depends on optional extras
        raise EmbeddingError(
            "EMBEDDING_PROVIDER=sentence_transformers needs `pip install -r requirements-ml.txt`."
        ) from error
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        return SentenceTransformer(name, device=device, local_files_only=True)
    except Exception:
        return SentenceTransformer(name, device=device)


def _ollama_embed(texts: Sequence[str]) -> np.ndarray:
    vectors: list[list[float]] = []
    for start in range(0, len(texts), OLLAMA_BATCH):
        batch = list(texts[start:start + OLLAMA_BATCH])
        try:
            response = requests.post(
                f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/embed",
                json={"model": model_name(), "input": batch, "keep_alive": settings.OLLAMA_KEEP_ALIVE},
                timeout=120,
            )
            response.raise_for_status()
        except requests.exceptions.RequestException as error:
            raise EmbeddingError(
                f"Ollama embedding failed ({model_name()} at {settings.OLLAMA_BASE_URL}): {error}. "
                f"Run `ollama pull {model_name()}`."
            ) from error
        vectors.extend(response.json().get("embeddings", []))
    if len(vectors) != len(texts):
        raise EmbeddingError(f"Ollama returned {len(vectors)} embeddings for {len(texts)} texts")
    return np.asarray(vectors, dtype=np.float32)


def encode_texts(texts: Sequence[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    if provider() == "sentence_transformers":
        model = _sentence_transformer(model_name())
        return model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
    return _ollama_embed(texts)
