import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0" # Lock to A100
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from pathlib import Path
import json
import ast
import csv
import torch
import fitz  # PyMuPDF
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

# Setup Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DOCS_DIR = PROJECT_ROOT / "data" / "raw" / "projects_docs"
PROCESSED_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "project_opportunities.csv"

# The columns we want in our final CSV
CSV_HEADERS = [
    "Filename", "Professors Name", "Project Type", "Project Title", 
    "Problem Statement", "Technical Skills", "Prequisite Course", 
    "Application Process", "Pre-requisite CGPA", "Project Outcome", "Credits"
]

def load_file_content(filepath):
    """Dynamically loads PDF (as images), Images, or TXT files."""
    ext = filepath.lower().split('.')[-1]
    
    if ext == 'pdf':
        doc = fitz.open(filepath)
        images = []
        for i in range(min(len(doc), 3)): # Cap at 3 pages to save VRAM
            page = doc.load_page(i)
            pix = page.get_pixmap(dpi=120) 
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            img.thumbnail((1200, 1200))
            images.append(img)
        return {"type": "images", "content": images}
        
    elif ext in ['png', 'jpg', 'jpeg']:
        img = Image.open(filepath).convert("RGB")
        img.thumbnail((1200, 1200))
        return {"type": "images", "content": [img]}
        
    elif ext == 'txt':
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
        # Truncate text slightly if it's absurdly long to fit context limits
        return {"type": "text", "content": text[:8000]}
        
    return None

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

def calculate_credits(project_type):
    """Applies IIIT-Delhi business logic to determine credits."""
    pt_upper = str(project_type).upper()
    if any(x in pt_upper for x in ["IP", "IS"]):
        return "4"
    elif any(x in pt_upper for x in ["BTP", "MTP", "THESIS", "CAPSTONE"]):
        return "8"
    else:
        return "NA"

def main():
    print("Loading Qwen2-VL-7B-Instruct for Project Extraction...")
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2-VL-7B-Instruct",
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-7B-Instruct")
    print("Model loaded successfully into A100 VRAM!\n")

    # Read existing CSV to avoid reprocessing files
    processed_files = set()
    file_exists = os.path.exists(PROCESSED_CSV_PATH)
    if file_exists:
        with open(PROCESSED_CSV_PATH, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None) # skip header
            for row in reader:
                if row: processed_files.add(row[0])

    os.makedirs(os.path.dirname(PROCESSED_CSV_PATH), exist_ok=True)
    
    # Open CSV in append mode
    with open(PROCESSED_CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
        if not file_exists:
            writer.writeheader()

        for filename in os.listdir(RAW_DOCS_DIR):
            if filename in processed_files:
                continue

            filepath = os.path.join(RAW_DOCS_DIR, filename)
            file_data = load_file_content(filepath)
            
            if not file_data:
                continue # Skip unsupported formats

            print(f"Processing Project Doc: {filename}...")

            try:
                content_blocks = []
                
                # Format the prompt based on file type
                if file_data["type"] == "images":
                    for img in file_data["content"]:
                        content_blocks.append({"type": "image", "image": img})
                else:
                    content_blocks.append({"type": "text", "text": f"Document Text:\n{file_data['content']}\n\n"})

                prompt_text = """
Extract the following details from this project/research opportunity document. Return ONLY a valid JSON object. Do not include markdown blocks.

Format exactly like this:
{
  "Professors Name": "<Extract professor names, or NA>",
  "Project Type": "<Extract if it is IP, IS, BTP, MTP, Thesis, or Capstone>",
  "Project Title": "<Extract title or main subject area>",
  "Problem Statement": "<1-2 sentence compact summary>",
  "Technical Skills": "<Extract required skills like Python, PyTorch, etc., or NA>",
  "Prequisite Course": "<Extract required completed courses, or NA>",
  "Application Process": "<Briefly state how to apply e.g., Google Form, Email CV, or NA>",
  "Pre-requisite CGPA": "<Extract required CGPA cutoff, or NA>",
  "Project Outcome": "<Extract expected outcome e.g., Publication, Internship, Software, or NA>"
}

Rules:
1. Replace placeholders with actual data. If missing, strictly output "NA".
2. Keep descriptions compact and objective.
"""
                content_blocks.append({"type": "text", "text": prompt_text.strip()})

                messages = [{"role": "user", "content": content_blocks}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                
                # Conditionally process vision inputs if images exist
                if file_data["type"] == "images":
                    image_inputs, video_inputs = process_vision_info(messages)
                    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to("cuda")
                else:
                    # Text-only input
                    inputs = processor(text=[text], padding=True, return_tensors="pt").to("cuda")

                generated_ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
                generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
                output_text = processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

                parsed_data = clean_json_response(output_text)
                
                if parsed_data:
                    # Apply Business Logic for Credits
                    project_type = parsed_data.get("Project Type", "NA")
                    credits = calculate_credits(project_type)
                    
                    # Prepare CSV Row
                    row_data = {
                        "Filename": filename,
                        "Professors Name": parsed_data.get("Professors Name", "NA"),
                        "Project Type": project_type,
                        "Project Title": parsed_data.get("Project Title", "NA"),
                        "Problem Statement": parsed_data.get("Problem Statement", "NA"),
                        "Technical Skills": parsed_data.get("Technical Skills", "NA"),
                        "Prequisite Course": parsed_data.get("Prequisite Course", "NA"),
                        "Application Process": parsed_data.get("Application Process", "NA"),
                        "Pre-requisite CGPA": parsed_data.get("Pre-requisite CGPA", "NA"),
                        "Project Outcome": parsed_data.get("Project Outcome", "NA"),
                        "Credits": credits
                    }
                    
                    writer.writerow(row_data)
                    f.flush() # Force write to disk immediately
                    print(f"  [SUCCESS] Extracted -> {project_type} ({credits} Credits) | {row_data['Professors Name']}")
                else:
                    print(f"  [DEBUG] Model outputted: {output_text.strip()}")

                # VRAM Cleanup
                del inputs
                del generated_ids
                torch.cuda.empty_cache()

            except Exception as e:
                print(f"  [ERROR] Failed to process {filename}: {e}")
                torch.cuda.empty_cache()

    print(f"\nFinished! All data safely appended to {PROCESSED_CSV_PATH}")

if __name__ == "__main__":
    main()
