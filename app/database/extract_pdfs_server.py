import os
# CRITICAL: Lock the script to ONLY use GPU 1 before loading PyTorch
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import json
import ast
import torch
import fitz  # PyMuPDF
from PIL import Image
from pathlib import Path
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# Setup Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PDF_DIR = PROJECT_ROOT / "data" / "raw" / "transcripts_pdf"
PROCESSED_JSON_PATH = PROJECT_ROOT / "data" / "processed" / "master_grades.json"


def convert_pdf_to_images(pdf_path):
    """Converts a PDF to PIL Images with strict resolution limits to prevent OOM."""
    doc = fitz.open(pdf_path)
    images = []
    
    for i in range(len(doc)):
        page = doc.load_page(i)
        # Drop DPI to 120. This is still perfectly crisp for OCR but uses 1/3rd the memory.
        pix = page.get_pixmap(dpi=120) 
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        
        img.thumbnail((1536, 1536))
        images.append(img)
        
    return images

def clean_json_response(raw_text):
    """Safely extracts JSON array from LLM output."""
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
    except Exception as e:
        print(f"  [!] Parse Error: {e}")
        return []

def main():
    print("Loading Qwen2-VL-7B-Instruct on GPU 1...")
    
    # Load the big 7B model in bfloat16 (Optimized for A100s)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-7B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct")
    print("Model loaded successfully into A100 VRAM!\n")

    all_students_data = {}
    if os.path.exists(PROCESSED_JSON_PATH):
        with open(PROCESSED_JSON_PATH, "r") as f:
            all_students_data = json.load(f)

    os.makedirs(os.path.dirname(PROCESSED_JSON_PATH), exist_ok=True)

    for filename in os.listdir(RAW_PDF_DIR):
        if not filename.endswith(".pdf"):
            continue

        roll_no = filename.replace(".pdf", "").strip()
        pdf_path = os.path.join(RAW_PDF_DIR, filename)
        
        if roll_no in all_students_data:
            continue

        print(f"Processing Transcript for {roll_no}...")
        student_courses = []

        try:
            pages = convert_pdf_to_images(pdf_path)
            
            for page_num, page_image in enumerate(pages):
                print(f"  Reading Page {page_num + 1}/{len(pages)}...")
                
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": page_image},
                            {"type": "text", "text": "Extract all academic courses listed in this transcript image.\n\nYou MUST format your response as a strict JSON array using this exact template:\n[\n  {\n    \"course_code\": \"<extracted code>\",\n    \"course_name\": \"<extracted name>\",\n    \"grade\": \"<extracted grade>\",\n    \"credits\": \"<extracted credits>\"\n  }\n]\n\nRules:\n1. Replace the <extracted> placeholders with the ACTUAL data written in the image.\n2. Do NOT invent courses.\n3. If there are no courses on this page, output exactly: []"}
                        ]
                    }
                ]

                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = processor(
                    text=[text],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt"
                ).to("cuda")

                # Strict generation to prevent hallucinations
                generated_ids = model.generate(
                    **inputs, 
                    max_new_tokens=1500,
                    do_sample=False
                )
                
                generated_ids_trimmed = [
                    out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                ]
                output_text = processor.batch_decode(
                    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )[0]

                parsed_courses = clean_json_response(output_text)
                if len(parsed_courses) == 0:
                    print(f"  [DEBUG] Model outputted: {output_text.strip()}")
                
                student_courses.extend(parsed_courses)

                # Keep A100 memory tidy
                del inputs
                del generated_ids
                torch.cuda.empty_cache()

            all_students_data[roll_no] = student_courses
            with open(PROCESSED_JSON_PATH, "w") as f:
                json.dump(all_students_data, f, indent=4)
                
            print(f"  [SUCCESS] Extracted {len(student_courses)} courses for {roll_no}")

        except Exception as e:
            print(f"  [ERROR] Failed to process {filename}: {e}")
            torch.cuda.empty_cache()

    print(f"\nFinished! All data saved to {PROCESSED_JSON_PATH}")

if __name__ == "__main__":
    main()
