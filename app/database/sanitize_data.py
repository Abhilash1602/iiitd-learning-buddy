from pathlib import Path
from typing import Optional

import pandas as pd
from dotenv import load_dotenv

from app.services.data_normalizer import hash_student_id


def hash_rollno(rollno: object, salt: Optional[str] = None) -> Optional[object]:
    """Return the shared pseudonymous id for a roll number.

    Missing values are returned unchanged. The salt comes from SECRET_SALT in .env.
    """
    try:
        if pd.isna(rollno) or not str(rollno).strip():
            return rollno
    except Exception:
        return rollno
    return hash_student_id(rollno, salt)


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def sanitize_file(input_path: Path, output_path: Path, hash_cols: list[str], drop_cols: list[str]) -> int:
    """Sanitize CSV by hashing specified columns and dropping given columns.

    Returns number of rows processed. Raises KeyError if expected hash column missing.
    """
    if not input_path.exists():
        print(f"Warning: {input_path} not found; skipping.")
        return 0

    df = pd.read_csv(input_path, dtype=str)
    rows = len(df)

    for col in hash_cols:
        if col not in df.columns:
            raise KeyError(f"Expected column '{col}' in {input_path.name}")
        df[col] = df[col].apply(hash_rollno)

    for c in drop_cols:
        if c in df.columns:
            df = df.drop(columns=[c])

    _ensure_parent(output_path)
    df.to_csv(output_path, index=False)
    print(f"Sanitized {input_path.name} -> {output_path} ({rows} rows)")
    return rows


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    load_dotenv(root / ".env")
    processed = root / "data" / "processed"
    sanitized = root / "data" / "sanitized"
    sanitized.mkdir(parents=True, exist_ok=True)

    # 1) master_resumes.csv -> hash Roll_Number
    sanitize_file(processed / "master_resumes.csv", sanitized / "master_resumes.csv", ["Roll_Number"], [])

    # 2) master_grades.csv -> hash Roll_Number
    sanitize_file(processed / "master_grades.csv", sanitized / "master_grades.csv", ["Roll_Number"], [])

    # 3) grade_list.csv -> hash 'Roll No', drop 'Name'
    sanitize_file(processed / "grade_list.csv", sanitized / "grade_list.csv", ["Roll No"], ["Name"])

    # 4) placements_review.csv -> hash 'Rolno.' (or 'Rolno') and drop 'Name'
    placements_path = processed / "placements_review.csv"
    if placements_path.exists():
        preview = pd.read_csv(placements_path, nrows=0)
        if "Rolno." in preview.columns:
            key = "Rolno."
        elif "Rolno" in preview.columns:
            key = "Rolno"
        else:
            raise KeyError("Expected 'Rolno.' or 'Rolno' column in placements_review.csv")

        sanitize_file(placements_path, sanitized / "placements_review.csv", [key], ["Name"])
    else:
        print("Warning: placements file placements_review.csv not found in data/processed/; skipping placements sanitization.")

    print("Sanitization complete. Outputs are in data/sanitized/")


if __name__ == "__main__":
    main()
