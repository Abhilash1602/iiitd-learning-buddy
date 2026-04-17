import json
import ast
from io import BytesIO
from typing import Optional, Dict, Any, List

from fastapi import UploadFile
from PyPDF2 import PdfReader
from docx import Document
import fitz
import pytesseract
from PIL import Image

import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info


# -----------------------------
# Basic text extraction
# -----------------------------
def extract_pdf_text(file_bytes: bytes) -> str:
    text_parts = []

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
    text_parts = []

    pdf_document = fitz.open(stream=file_bytes, filetype="pdf")

    for page_num in range(len(pdf_document)):
        page = pdf_document.load_page(page_num)

        pix = page.get_pixmap()
        img_bytes = pix.tobytes("png")

        image = Image.open(BytesIO(img_bytes))
        page_text = pytesseract.image_to_string(image)

        if page_text:
            page_text = page_text.strip()
            if page_text:
                text_parts.append(page_text)

    pdf_document.close()
    return "\n\n".join(text_parts).strip()


def extract_docx_text(file_bytes: bytes) -> str:
    text_parts = []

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

    cleaned_text = extracted_text.strip()

    if len(cleaned_text) < 100:
        return True

    return False


# -----------------------------
# Simple transcript detection
# -----------------------------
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


# -----------------------------
# VLM Loader (load once)
# -----------------------------
class VLMTranscriptExtractor:
    def __init__(self):
        self.model = None
        self.processor = None

    def load_model(self):
        if self.model is None or self.processor is None:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                "Qwen/Qwen2-VL-7B-Instruct",
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto"
            )
            self.processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct")

    def convert_pdf_to_images(self, file_bytes: bytes) -> List[Image.Image]:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        images = []

        for i in range(len(doc)):
            page = doc.load_page(i)
            pix = page.get_pixmap(dpi=120)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            img.thumbnail((1536, 1536))
            images.append(img)

        doc.close()
        return images

    def clean_json_response(self, raw_text: str):
        try:
            start = raw_text.find('[')
            end = raw_text.rfind(']') + 1

            if start != -1 and end != 0:
                json_str = raw_text[start:end]
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    return ast.literal_eval(json_str)

            return []
        except Exception:
            return []

    def extract_from_pdf_bytes(self, file_bytes: bytes) -> List[Dict[str, Any]]:
        self.load_model()
        pages = self.convert_pdf_to_images(file_bytes)
        student_courses = []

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
                                "    \"course_code\": \"...\",\n"
                                "    \"course_name\": \"...\",\n"
                                "    \"grade\": \"...\",\n"
                                "    \"credits\": \"...\"\n"
                                "  }\n"
                                "]\n\n"
                                "Rules:\n"
                                "1. Do not invent data.\n"
                                "2. If no courses are present, return exactly [].\n"
                                "3. Preserve values exactly as written.\n"
                            )
                        }
                    ]
                }
            ]

            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            image_inputs, video_inputs = process_vision_info(messages)

            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt"
            ).to("cuda" if torch.cuda.is_available() else "cpu")

            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=1500,
                do_sample=False
            )

            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]

            output_text = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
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


# -----------------------------
# Unified extraction entry point
# -----------------------------
async def extract_upload_file_data(upload_file: Optional[UploadFile]) -> Dict[str, Any]:
    if upload_file is None:
        return {
            "raw_text": "",
            "structured_data": [],
            "document_type": "unknown",
            "extraction_method": "none"
        }

    file_bytes = await upload_file.read()

    if not file_bytes:
        return {
            "raw_text": "",
            "structured_data": [],
            "document_type": "unknown",
            "extraction_method": "none"
        }

    filename = upload_file.filename.lower()

    if filename.endswith(".docx"):
        raw_text = extract_docx_text(file_bytes)
        return {
            "raw_text": raw_text,
            "structured_data": [],
            "document_type": "resume",
            "extraction_method": "docx"
        }

    if filename.endswith(".pdf"):
        raw_text = extract_pdf_text(file_bytes)
        extraction_method = "pdf_reader"

        if is_text_bad(raw_text):
            raw_text = extract_pdf_text_with_ocr(file_bytes)
            extraction_method = "ocr"

        if is_likely_transcript(raw_text, filename):
            structured_data = vlm_extractor.extract_from_pdf_bytes(file_bytes)
            return {
                "raw_text": raw_text,
                "structured_data": structured_data,
                "document_type": "transcript",
                "extraction_method": "vlm" if structured_data else extraction_method
            }

        return {
            "raw_text": raw_text,
            "structured_data": [],
            "document_type": "unknown",
            "extraction_method": extraction_method
        }

    return {
        "raw_text": "",
        "structured_data": [],
        "document_type": "unknown",
        "extraction_method": "unsupported"
    }