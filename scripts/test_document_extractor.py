import asyncio
from pathlib import Path
from types import SimpleNamespace

from app.services.document_extractor import extract_upload_file_text


class MockUploadFile:
    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        self.filename = self.file_path.name

    async def read(self):
        return self.file_path.read_bytes()


async def main():
    test_files = [
        "sample_resume.pdf",
        "sample_resume.docx",
        "sample_transcript.pdf",
    ]

    for file_name in test_files:
        file_path = Path(file_name)

        if not file_path.exists():
            print(f"File not found: {file_name}")
            continue

        mock_file = MockUploadFile(file_name)
        extracted_text = await extract_upload_file_text(mock_file)

        print("=" * 80)
        print(f"Testing file: {file_name}")
        print(f"Characters extracted: {len(extracted_text)}")
        print("-" * 80)

        if extracted_text:
            print(extracted_text[:2000]) 
        else:
            print("No text extracted")

        print("\n")

if __name__ == "__main__":
    asyncio.run(main())