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

    def _normalize_text(self, text: str) -> str:
        text = re.sub(r"\r", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text).strip()
        return text

    def _normalize_regulation_text(self, text: str) -> str:
        text = self._normalize_text(text)
        text = re.sub(
            r"(?<!\n)(?=(?:section|rule|clause|chapter|appendix|part)\b\s+\d+)",
            "\n",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"(?<!\n)(?=\d+(?:\.\d+)*\s+[A-Z])", "\n", text)
        text = re.sub(
            r"(?<!\n)(?=(?:[a-z]\.|[ivxlcdm]+\.)\s+[A-Z])",
            "\n",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"(?<!\n)(?=(?:•|-)\s+[A-Z])", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def _is_regulation_heading(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return False
        return bool(
            re.match(
                r"^(section|rule|clause|chapter|appendix|part)\b|^\d+(\.\d+)*\s+|^[A-Z][A-Z \-\(\)0-9&/,]{6,}$",
                stripped,
                flags=re.IGNORECASE,
            )
        )

    def _is_regulation_list_item(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return False
        return bool(
            re.match(
                r"^(?:[a-z]\.|[ivxlcdm]+\.)\s+|^[•\-]\s+",
                stripped,
                flags=re.IGNORECASE,
            )
        )

    def _build_regulation_unit(
        self,
        text: str,
        section_heading: str,
        unit_type: str,
        unit_index: int,
    ) -> Dict[str, Any]:
        normalized_text = text.strip()
        lowered = normalized_text.lower()
        requirement_keywords = [
            "mandatory",
            "compulsory",
            "must complete",
            "must earn",
            "required to complete",
            "required to earn",
            "core courses",
            "bucket of core courses",
            "bucket courses",
            "graduation requirement",
            "course work requirement",
        ]
        contains_term_hint = bool(
            re.search(r"\bmonsoon\b|\bwinter\b|\bsemester\b|\bterm\b", lowered)
        )
        matched_requirement_keywords = [
            keyword for keyword in requirement_keywords if keyword in lowered
        ]
        course_codes = re.findall(r"\b[A-Z]{2,4}\s?-?\d{3}[A-Z]?\b", normalized_text)
        return {
            "unit_index": unit_index,
            "text": normalized_text,
            "section_heading": section_heading,
            "unit_type": unit_type,
            "contains_course_code": bool(course_codes),
            "course_code_count": len(course_codes),
            "contains_requirement_keyword": bool(matched_requirement_keywords),
            "requirement_keyword_count": len(matched_requirement_keywords),
            "contains_term_hint": contains_term_hint,
        }

    def split_regulation_into_units(self, text: str) -> List[Dict[str, Any]]:
        if not text or not text.strip():
            return []

        normalized_text = self._normalize_regulation_text(text)
        lines = normalized_text.split("\n")
        units: List[Dict[str, Any]] = []
        current_section = ""
        current_paragraph: List[str] = []

        def flush_paragraph() -> None:
            nonlocal current_paragraph
            if not current_paragraph:
                return
            paragraph_text = " ".join(current_paragraph).strip()
            if paragraph_text:
                units.append(
                    self._build_regulation_unit(
                        text=paragraph_text,
                        section_heading=current_section,
                        unit_type="paragraph",
                        unit_index=len(units),
                    )
                )
            current_paragraph = []

        for raw_line in lines:
            stripped = raw_line.strip()
            if not stripped:
                flush_paragraph()
                continue

            if self._is_regulation_heading(stripped):
                flush_paragraph()
                current_section = stripped
                units.append(
                    self._build_regulation_unit(
                        text=stripped,
                        section_heading=current_section,
                        unit_type="heading",
                        unit_index=len(units),
                    )
                )
                continue

            if self._is_regulation_list_item(stripped):
                flush_paragraph()
                units.append(
                    self._build_regulation_unit(
                        text=stripped,
                        section_heading=current_section,
                        unit_type="list_item",
                        unit_index=len(units),
                    )
                )
                continue

            current_paragraph.append(stripped)

        flush_paragraph()
        return units

    def split_into_units(self, text: str) -> List[str]:
        if not text or not text.strip():
            return []

        text = self._normalize_text(text)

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

    def chunk_regulation_text(
        self,
        text: str,
        source_name: str = "regulation.pdf",
        max_chunk_chars: int = 950,
        min_chunk_chars: int = 180,
    ) -> List[Dict[str, Any]]:
        units = self.split_regulation_into_units(text)
        if not units:
            return []

        chunks: List[Dict[str, Any]] = []
        current_units: List[Dict[str, Any]] = []

        def flush_chunk() -> None:
            nonlocal current_units
            if not current_units:
                return
            chunk_text = "\n".join(unit["text"] for unit in current_units).strip()
            if not chunk_text:
                current_units = []
                return
            section_headings = [
                str(unit.get("section_heading", "")).strip()
                for unit in current_units
                if str(unit.get("section_heading", "")).strip()
            ]
            unique_headings: List[str] = []
            for heading in section_headings:
                if heading not in unique_headings:
                    unique_headings.append(heading)
            unit_types = [
                str(unit.get("unit_type", "")).strip()
                for unit in current_units
                if str(unit.get("unit_type", "")).strip()
            ]
            unique_unit_types: List[str] = []
            for unit_type in unit_types:
                if unit_type not in unique_unit_types:
                    unique_unit_types.append(unit_type)
            contains_course_code = any(
                bool(unit.get("contains_course_code")) for unit in current_units
            )
            contains_requirement_keyword = any(
                bool(unit.get("contains_requirement_keyword")) for unit in current_units
            )
            contains_term_hint = any(
                bool(unit.get("contains_term_hint")) for unit in current_units
            )
            chunks.append(
                {
                    "chunk_id": len(chunks),
                    "text": chunk_text,
                    "source": source_name,
                    "start_unit": int(current_units[0].get("unit_index", 0)),
                    "end_unit": int(current_units[-1].get("unit_index", 0)),
                    "section_heading": " | ".join(unique_headings[:3]),
                    "unit_types": " | ".join(unique_unit_types),
                    "contains_course_code": contains_course_code,
                    "contains_requirement_keyword": contains_requirement_keyword,
                    "contains_term_hint": contains_term_hint,
                    "course_code_count": sum(
                        int(unit.get("course_code_count", 0)) for unit in current_units
                    ),
                    "requirement_keyword_count": sum(
                        int(unit.get("requirement_keyword_count", 0))
                        for unit in current_units
                    ),
                }
            )
            current_units = []

        for unit in units:
            unit_text = str(unit.get("text", "")).strip()
            if not unit_text:
                continue

            candidate_units = [*current_units, unit]
            candidate_text = "\n".join(
                item.get("text", "") for item in candidate_units
            ).strip()

            starts_new_heading = (
                bool(current_units)
                and unit.get("unit_type") == "heading"
                and current_units[-1].get("section_heading") != unit.get("section_heading")
            )

            if starts_new_heading or len(candidate_text) > max_chunk_chars:
                flush_chunk()
                current_units = [unit]
                continue

            current_units.append(unit)

            if (
                len(candidate_text) >= min_chunk_chars
                and unit.get("unit_type") == "list_item"
                and current_units[0].get("section_heading") == unit.get("section_heading")
            ):
                flush_chunk()

        flush_chunk()
        return chunks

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
