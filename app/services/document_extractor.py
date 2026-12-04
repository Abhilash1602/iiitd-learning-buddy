import ast
import json
from io import BytesIO
from typing import Any, Dict, List, Optional

import torch
from fastapi import UploadFile

try:
    import fitz
except ImportError:
    fitz = None

try:
    from docx import Document
except ImportError:
    Document = None

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    from PyPDF2 import PdfReader
except ImportError:
    PdfReader = None

try:
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
except ImportError:
    AutoProcessor = None
    Qwen2VLForConditionalGeneration = None

try:
    from qwen_vl_utils import process_vision_info
except ImportError:
    process_vision_info = None

try:
    import pytesseract
except ImportError:
    pytesseract = None


def extract_pdf_text(file_bytes: bytes) -> str:
    if PdfReader is None:
        return ""

    text_parts: List[str] = []

    pdf_stream = BytesIO(file_bytes)
    reader = PdfReader(pdf_stream)

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            page_text = page_text.strip()
            if page_text:
                text_parts.append(page_text)

    return "\n\n".join(text_parts).strip()


def extract_pdf_text_with_ocr(file_bytes: bytes) -> str:
    if pytesseract is None or fitz is None or Image is None:
        return ""

    text_parts: List[str] = []
    pdf_document = None

    try:
        pdf_document = fitz.open(stream=file_bytes, filetype="pdf")

        for page_num in range(len(pdf_document)):
            page = pdf_document.load_page(page_num)
            pix = page.get_pixmap()
            img_bytes = pix.tobytes("png")

            image = Image.open(BytesIO(img_bytes))

            try:
                page_text = pytesseract.image_to_string(image)
            except Exception:
                # OCR is an optional enhancement. If the local Tesseract binary
                # or language data is unavailable, fall back to non-OCR parsing
                # instead of failing the whole upload request.
                return ""

            if page_text:
                page_text = page_text.strip()
                if page_text:
                    text_parts.append(page_text)

        return "\n\n".join(text_parts).strip()
    except Exception:
        return ""
    finally:
        if pdf_document is not None:
            pdf_document.close()


def extract_docx_text(file_bytes: bytes) -> str:
    if Document is None:
        return ""

    text_parts: List[str] = []

    docx_stream = BytesIO(file_bytes)
    document = Document(docx_stream)

    for para in document.paragraphs:
        para_text = para.text.strip()
        if para_text:
            text_parts.append(para_text)

    return "\n".join(text_parts).strip()


def is_text_bad(extracted_text: str) -> bool:
    if not extracted_text:
        return True
    return len(extracted_text.strip()) < 100


def is_likely_transcript(text: str, filename: str) -> bool:
    filename = filename.lower()

    if "transcript" in filename or "grade" in filename:
        return True

    text_lower = text.lower()
    keywords = [
        "course code",
        "course name",
        "grade",
        "credits",
        "semester",
        "sgpa",
        "cgpa",
        "roll no",
    ]

    matches = sum(1 for kw in keywords if kw in text_lower)
    return matches >= 2


def is_likely_resume(text: str, filename: str) -> bool:
    filename = filename.lower()

    if "resume" in filename or "cv" in filename:
        return True

    text_lower = text.lower()
    keywords = [
        "education",
        "skills",
        "experience",
        "projects",
        "internship",
        "work experience",
    ]

    matches = sum(1 for kw in keywords if kw in text_lower)
    return matches >= 2


RESUME_JSON_TEMPLATE = {
    "hometown": "N/A",
    "10th": {"school": "N/A", "year": "N/A", "marks": "N/A"},
    "12th": {"school": "N/A", "year": "N/A", "marks": "N/A"},
    "work_experience": [],
    "projects": [],
    "gate_rank": "N/A",
}


def normalize_resume_json(data: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(data, dict):
        return dict(RESUME_JSON_TEMPLATE)

    normalized = dict(RESUME_JSON_TEMPLATE)
    normalized["hometown"] = str(data.get("hometown", "N/A") or "N/A")
    normalized["gate_rank"] = str(data.get("gate_rank", "N/A") or "N/A")

    for key in ["10th", "12th"]:
        value = data.get(key, {})
        if not isinstance(value, dict):
            value = {}
        normalized[key] = {
            "school": str(value.get("school", "N/A") or "N/A"),
            "year": str(value.get("year", "N/A") or "N/A"),
            "marks": str(value.get("marks", "N/A") or "N/A"),
        }

    work_experience = data.get("work_experience", [])
    if isinstance(work_experience, list):
        normalized["work_experience"] = [
            {
                "company": str(item.get("company", "N/A") or "N/A"),
                "role": str(item.get("role", "N/A") or "N/A"),
            }
            for item in work_experience
            if isinstance(item, dict)
        ]

    projects = data.get("projects", [])
    if isinstance(projects, list):
        normalized["projects"] = [
            {
                "name": str(item.get("name", "N/A") or "N/A"),
                "description": str(item.get("description", "N/A") or "N/A"),
            }
            for item in projects
            if isinstance(item, dict)
        ]

    return normalized


def clean_resume_json_response(raw_text: str) -> Dict[str, Any]:
    if not raw_text:
        return dict(RESUME_JSON_TEMPLATE)

    try:
        start = raw_text.find("{")
        end = raw_text.rfind("}") + 1
        if start == -1 or end == 0:
            return dict(RESUME_JSON_TEMPLATE)

        json_str = raw_text[start:end]
        try:
            parsed = json.loads(json_str)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(json_str)
    except Exception:
        return dict(RESUME_JSON_TEMPLATE)

    return normalize_resume_json(parsed)


class VLMTranscriptExtractor:
    def __init__(self) -> None:
        self.model = None
        self.processor = None

    def load_model(self) -> None:
        if (
            Qwen2VLForConditionalGeneration is None
            or AutoProcessor is None
            or process_vision_info is None
        ):
            raise RuntimeError("Transcript VLM dependencies are not installed.")

        if self.model is None or self.processor is None:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                "Qwen/Qwen2-VL-7B-Instruct",
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
            )
            self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct")

    def convert_pdf_to_images(self, file_bytes: bytes) -> List[Any]:
        if fitz is None or Image is None:
            return []

        doc = fitz.open(stream=file_bytes, filetype="pdf")
        images: List[Any] = []

        for i in range(len(doc)):
            page = doc.load_page(i)
            pix = page.get_pixmap(dpi=120)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            img.thumbnail((1536, 1536))
            images.append(img)

        doc.close()
        return images

    def clean_json_response(self, raw_text: str) -> List[Dict[str, Any]]:
        try:
            start = raw_text.find("[")
            end = raw_text.rfind("]") + 1

            if start != -1 and end != 0:
                json_str = raw_text[start:end]
                try:
                    parsed = json.loads(json_str)
                except json.JSONDecodeError:
                    parsed = ast.literal_eval(json_str)

                return parsed if isinstance(parsed, list) else []
            return []
        except Exception:
            return []

    def extract_from_pdf_bytes(self, file_bytes: bytes) -> List[Dict[str, Any]]:
        self.load_model()
        pages = self.convert_pdf_to_images(file_bytes)
        student_courses: List[Dict[str, Any]] = []

        for page_image in pages:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": page_image},
                        {
                            "type": "text",
                            "text": (
                                "Extract all academic courses listed in this transcript image.\n\n"
                                "Return only a strict JSON array in this format:\n"
                                "[\n"
                                "  {\n"
                                '    "course_code": "...",\n'
                                '    "course_name": "...",\n'
                                '    "grade": "...",\n'
                                '    "credits": "..."\n'
                                "  }\n"
                                "]\n\n"
                                "Rules:\n"
                                "1. Do not invent data.\n"
                                "2. If no courses are present, return exactly [].\n"
                                "3. Preserve values exactly as written.\n"
                            ),
                        },
                    ],
                }
            ]

            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            image_inputs, video_inputs = process_vision_info(messages)

            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to("cuda" if torch.cuda.is_available() else "cpu")

            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=1500,
                do_sample=False,
            )

            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]

            output_text = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

            parsed_courses = self.clean_json_response(output_text)
            if parsed_courses:
                student_courses.extend(parsed_courses)

            del inputs
            del generated_ids
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return student_courses


vlm_extractor = VLMTranscriptExtractor()


def build_resume_prompt(raw_text: str) -> str:
    return f"""
Extract the following details from this resume. Return ONLY a valid JSON object.

Format exactly like this:
{json.dumps(RESUME_JSON_TEMPLATE, indent=2)}

Rules:
1. Replace placeholders with actual data.
2. If a section is missing, put "N/A" for strings or [] for lists.
3. Keep project descriptions extremely compact (1 short sentence max).
4. Do not include markdown formatting.

Resume text:
{raw_text}
""".strip()


def extract_resume_structured_data_from_text(raw_text: str) -> Dict[str, Any]:
    if not raw_text or not raw_text.strip():
        return dict(RESUME_JSON_TEMPLATE)

    # Local import avoids circular dependency during startup.
    from app.services.llm_service import call_llm

    output_text = call_llm(
        build_resume_prompt(raw_text),
        system_prompt="You extract structured fields from resumes and return only valid JSON.",
        role="planner",
        json_mode=True,
    )
    return clean_resume_json_response(output_text)


async def extract_upload_file_data(
    upload_file: Optional[UploadFile],
    expected_document_type: Optional[str] = None,
) -> Dict[str, Any]:
    if upload_file is None:
        return {
            "raw_text": "",
            "structured_data": [],
            "document_type": "unknown",
            "extraction_method": "none",
        }

    file_bytes = await upload_file.read()

    if not file_bytes:
        return {
            "raw_text": "",
            "structured_data": [],
            "document_type": "unknown",
            "extraction_method": "none",
        }

    filename = (upload_file.filename or "").lower()

    if filename.endswith(".docx"):
        raw_text = extract_docx_text(file_bytes)

        if expected_document_type == "resume" or is_likely_resume(raw_text, filename):
            structured_data = extract_resume_structured_data_from_text(raw_text)
            return {
                "raw_text": raw_text,
                "structured_data": structured_data,
                "document_type": "resume",
                "extraction_method": "docx_llm_json",
            }

        return {
            "raw_text": raw_text,
            "structured_data": [],
            "document_type": "unknown",
            "extraction_method": "docx",
        }

    if filename.endswith(".pdf"):
        raw_text = extract_pdf_text(file_bytes)
        extraction_method = "pdf_reader"

        if is_text_bad(raw_text):
            ocr_text = extract_pdf_text_with_ocr(file_bytes)
            if ocr_text:
                raw_text = ocr_text
                extraction_method = "ocr"

        if expected_document_type == "resume" or is_likely_resume(raw_text, filename):
            structured_data = extract_resume_structured_data_from_text(raw_text)
            return {
                "raw_text": raw_text,
                "structured_data": structured_data,
                "document_type": "resume",
                "extraction_method": f"{extraction_method}_resume_json",
            }

        if expected_document_type == "transcript" or is_likely_transcript(raw_text, filename):
            structured_data = vlm_extractor.extract_from_pdf_bytes(file_bytes)
            return {
                "raw_text": raw_text,
                "structured_data": structured_data,
                "document_type": "transcript",
                "extraction_method": "vlm" if structured_data else extraction_method,
            }

        if expected_document_type == "regulation":
            return {
                "raw_text": raw_text,
                "structured_data": [],
                "document_type": "regulation",
                "extraction_method": extraction_method,
            }

        return {
            "raw_text": raw_text,
            "structured_data": [],
            "document_type": "unknown",
            "extraction_method": extraction_method,
        }

    return {
        "raw_text": "",
        "structured_data": [],
        "document_type": "unknown",
        "extraction_method": "unsupported",
    }
