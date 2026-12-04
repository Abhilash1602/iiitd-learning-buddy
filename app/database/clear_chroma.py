"""
Safe helper to remove the persistent Chroma DB directory.
Use this when you want to completely flush previously uploaded vectors.
Stop the FastAPI server before running this.
"""
from pathlib import Path
import shutil
import sys

from app.core.config import settings

CHROMA_DIR = Path(settings.CHROMA_DIR)

if __name__ == "__main__":
    print(f"Target Chroma directory: {CHROMA_DIR}")
    if not CHROMA_DIR.exists():
        print("No chroma_db directory found — nothing to delete.")
        sys.exit(0)
    confirm = input("Are you sure you want to DELETE the Chroma DB directory and all its contents? (yes/NO): ")
    if confirm.strip().lower() != "yes":
        print("Aborted.")
        sys.exit(0)
    try:
        shutil.rmtree(CHROMA_DIR)
        print("Deleted chroma_db directory. Recreate by restarting the server or re-running uploads.")
    except Exception as e:
        print("Failed to delete chroma_db:", e)
        sys.exit(2)
