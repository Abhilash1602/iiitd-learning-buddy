import re
from typing import List, Dict, Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class SemanticChunker:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.device = self._get_device()
        self.model = None

    def _get_device(self) -> str:
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def split_into_units(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []

        text = re.sub(r"\r", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text).strip()

        lines = text.split("\n")
        blocks = []
        current_block = []

        for line in lines:
            stripped = line.strip()
            if not stripped:
                if current_block:
                    blocks.append(" ".join(current_block).strip())
                    current_block = []
                continue

            is_header = bool(
                re.match(
                    r"^(section|rule|clause|chapter|appendix|part)\b|^\d+(\.\d+)*\s+|^[A-Z][A-Z \-\(\)0-9]{5,}$",
                    stripped,
                    flags=re.IGNORECASE,
                )
            )

            if is_header and current_block:
                blocks.append(" ".join(current_block).strip())
                current_block = [stripped]
            else:
                current_block.append(stripped)

        if current_block:
            blocks.append(" ".join(current_block).strip())

        units = []
        for block in blocks:
            sentences = re.split(r'(?<=[.!?])\s+', block)
            temp = []

            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue

                temp.append(sent)

                if len(" ".join(temp)) >= 300:
                    units.append(" ".join(temp).strip())
                    temp = []

            if temp:
                units.append(" ".join(temp).strip())

        return [u for u in units if len(u) > 30]

    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    def _ensure_model(self) -> SentenceTransformer:
        if self.model is None:
            try:
                self.model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    local_files_only=True,
                )
            except Exception:
                self.model = SentenceTransformer(self.model_name, device=self.device)
        return self.model

    def encode_texts(self, texts: List[str]) -> np.ndarray:
        model = self._ensure_model()
        return model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def chunk_text(
        self,
        text: str,
        source_name: str = "regulation.pdf",
        similarity_threshold: float = 0.72,
        max_chunk_chars: int = 1400,
        min_chunk_chars: int = 300,
    ) -> List[Dict[str, Any]]:
        units = self.split_into_units(text)
        if not units:
            return []

        embeddings = self.encode_texts(units)

        chunks: List[Dict[str, Any]] = []
        current_text = units[0]
        current_start = 0

        for i in range(1, len(units)):
            prev_emb = embeddings[i - 1]
            curr_emb = embeddings[i]
            sim = self.cosine_similarity(prev_emb, curr_emb)

            forced_break = bool(
                re.match(
                    r"^(section|rule|clause|chapter|appendix|part)\b|^\d+(\.\d+)*\s+",
                    units[i],
                    flags=re.IGNORECASE,
                )
            )

            candidate = (current_text + "\n" + units[i]).strip()

            if forced_break or sim < similarity_threshold or len(candidate) > max_chunk_chars:
                chunks.append(
                    {
                        "chunk_id": len(chunks),
                        "text": current_text.strip(),
                        "source": source_name,
                        "start_unit": current_start,
                        "end_unit": i - 1,
                    }
                )
                current_text = units[i]
                current_start = i
            else:
                current_text = candidate

        if current_text.strip():
            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "text": current_text.strip(),
                    "source": source_name,
                    "start_unit": current_start,
                    "end_unit": len(units) - 1,
                }
            )

        merged_chunks: List[Dict[str, Any]] = []
        for chunk in chunks:
            if (
                merged_chunks
                and len(chunk["text"]) < min_chunk_chars
                and len(merged_chunks[-1]["text"]) + len(chunk["text"]) < max_chunk_chars
            ):
                merged_chunks[-1]["text"] += "\n" + chunk["text"]
                merged_chunks[-1]["end_unit"] = chunk["end_unit"]
            else:
                merged_chunks.append(chunk)

        return merged_chunks

document_chunker = SemanticChunker()
