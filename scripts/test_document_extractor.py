"""Manual check of upload extraction on your own files.

    python -m scripts.test_document_extractor path\to\resume.pdf --type resume
    python -m scripts.test_document_extractor path\to\transcript.pdf --type transcript

Prints counts and detected fields only (no raw personal text). Resume
extraction calls the configured LLM; transcript parsing does not.
"""

import argparse
import asyncio
import json
from pathlib import Path

from app.services.document_extractor import extract_upload_file_data


class LocalUploadFile:
    def __init__(self, file_path: Path):
        self.file_path = file_path
        self.filename = file_path.name

    async def read(self) -> bytes:
        return self.file_path.read_bytes()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--type", choices=["resume", "transcript", "regulation"], default=None)
    args = parser.parse_args()

    for name in args.files:
        path = Path(name)
        if not path.exists():
            print(f"File not found: {name}")
            continue
        result = await extract_upload_file_data(LocalUploadFile(path), expected_document_type=args.type)
        structured = result.get("structured_data")
        print("=" * 70)
        print(f"{path.name}: type={result['document_type']} method={result['extraction_method']}"
              f" chars={len(result.get('raw_text', ''))}")
        if result["document_type"] == "transcript":
            print(f"  courses parsed: {len(structured)}; meta: "
                  f"{json.dumps({k: v for k, v in result.get('transcript_meta', {}).items() if k != 'terms'})}")
        elif result["document_type"] == "resume":
            print(f"  skills: {structured.get('skills', [])[:15]}")
            print(f"  projects: {len(structured.get('projects', []))}, work items: {len(structured.get('work_experience', []))}")


if __name__ == "__main__":
    asyncio.run(main())
