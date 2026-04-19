import os
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"] = "0" # Lock to A100

import json
import ast
import torch
import fitz  # PyMuPDF
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from pathlib import Path

# Setup Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_RESUME_DIR = PROJECT_ROOT / "data" / "raw" / "resume"
PROCESSED_JSON_PATH = PROJECT_ROOT / "data" / "processed" / "master_resumes.json"

def convert_pdf_to_images(pdf_path):
    """Converts a multi-page resume into a list of PIL Images."""
    doc = fitz.open(pdf_path)
    images = []
    
    for i in range(len(doc)):
        page = doc.load_page(i)
        pix = page.get_pixmap(dpi=120) 
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        # Cap at 1536 to save VRAM while keeping text crisp
        img.thumbnail((1024, 1024))
        images.append(img)
        
    return images

def clean_json_response(raw_text):
    """Safely extracts JSON object from LLM output."""
    try:
        start = raw_text.find('{')
        end = raw_text.rfind('}') + 1
        if start != -1 and end != 0:
            json_str = raw_text[start:end]
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                return ast.literal_eval(json_str)
        return {}
    except Exception as e:
        print(f"  [!] Parse Error: {e}")
        return {}

def main():
    print("Loading Qwen2-VL-7B-Instruct for Resumes...")
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-7B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct")
    print("Model loaded successfully into A100 VRAM!\n")

    all_resumes_data = {}
    if os.path.exists(PROCESSED_JSON_PATH):
        with open(PROCESSED_JSON_PATH, "r", encoding="utf-8") as f:
            all_resumes_data = json.load(f)

    os.makedirs(os.path.dirname(PROCESSED_JSON_PATH), exist_ok=True)

    for filename in os.listdir(RAW_RESUME_DIR):
        if not filename.endswith(".pdf"):
            continue

        roll_no = filename.replace(".pdf", "").strip()
        pdf_path = os.path.join(RAW_RESUME_DIR, filename)
        
        if roll_no in all_resumes_data:
            print(f"Skipping {roll_no} (Already processed)")
            continue

        print(f"Processing Resume for {roll_no}...")

        try:
            pages = convert_pdf_to_images(pdf_path)
            
            # Format ALL pages into the single prompt so it doesn't lose context
            content_blocks = [{"type": "image", "image": page} for page in pages]
            
            prompt_text = """
Extract the following details from this resume. Return ONLY a valid JSON object. Do not include markdown formatting.

Format exactly like this:
{
  "hometown": "<city/state inferred from address>",
  "10th": {"school": "<name>", "year": "<year>", "marks": "<marks/cgpa>"},
  "12th": {"school": "<name>", "year": "<year>", "marks": "<marks/percentage>"},
  "work_experience": [{"company": "<name>", "role": "<title>"}],
  "projects": [{"name": "<project name>", "description": "<1 sentence basic summary>"}],
  "gate_rank": "<list all gate ranks found, or 'N/A'>"
}

Rules:
1. Replace placeholders with actual data.
2. If a section is missing, put "N/A" for strings or [] for lists.
3. Keep project descriptions extremely compact (1 short sentence max).
"""
            content_blocks.append({"type": "text", "text": prompt_text.strip()})

            messages = [{"role": "user", "content": content_blocks}]

            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt"
            ).to("cuda")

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

            parsed_resume = clean_json_response(output_text)
            
            if not parsed_resume:
                print(f"  [DEBUG] Model outputted: {output_text.strip()}")
            else:
                all_resumes_data[roll_no] = parsed_resume
                print(f"  [SUCCESS] Extracted resume data for {roll_no}")

            # Save incrementally
            with open(PROCESSED_JSON_PATH, "w", encoding="utf-8") as f:
                json.dump(all_resumes_data, f, indent=4)

            # Keep A100 memory tidy
            del inputs
            del generated_ids
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"  [ERROR] Failed to process {filename}: {e}")
            torch.cuda.empty_cache()

    print(f"\nFinished! All data saved to {PROCESSED_JSON_PATH}")

if __name__ == "__main__":
    main()
