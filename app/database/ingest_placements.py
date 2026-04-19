
"""
Ingest anonymized placement relationships from processed CSV into Neo4j.

Input CSV: data/processed/placements_review.csv
Expected columns: Name, Rolno., company_name, Offer_Date
Privacy rule: Name is ignored and never written to Neo4j.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable, List

import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase


ROOT_DIR = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT_DIR / "data" / "processed" / "placements_review.csv"
ENV_PATH = ROOT_DIR / ".env"


def chunked(items: List[dict], chunk_size: int) -> Iterable[List[dict]]:
    """Yield fixed-size chunks from a list."""
    for i in range(0, len(items), chunk_size):
        yield items[i : i + chunk_size]


def hash_roll_number(roll_number: str, secret_salt: str) -> str:
    """Hash roll number + secret salt with SHA-256."""
    payload = f"{roll_number.strip().upper()}{secret_salt}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> None:
    load_dotenv(dotenv_path=ENV_PATH)
    neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password = os.getenv("NEO4J_PASSWORD", "")
    secret_salt = os.getenv("SECRET_SALT", "")

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Processed placements CSV not found: {CSV_PATH}")
    if not secret_salt:
        raise ValueError(
            "SECRET_SALT is missing or empty in .env. Set SECRET_SALT before ingestion."
        )

    print(f"Reading processed placements CSV from: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH).fillna("")

    required_columns = ["Rolno.", "company_name", "Offer_Date"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}. Available columns: {list(df.columns)}"
        )

    rows: List[dict] = []
    for _, row in df.iterrows():
        # STRICT PRIVACY: do not read/use Name column for ingestion.
        roll = str(row["Rolno."]).strip()
        company_name = str(row["company_name"]).strip()
        offer_date = str(row["Offer_Date"]).strip()
        if not roll or not company_name:
            continue

        rows.append(
            {
                "company_name": company_name,
                "hashed_id": hash_roll_number(roll, secret_salt),
                "offer_date": offer_date,
            }
        )

    if not rows:
        print("No valid placement rows found in CSV. Nothing to ingest.")
        return

    query = """
    UNWIND $rows AS row
    MERGE (com:Company {name: row.company_name})
    MERGE (s:Student {hash_id: row.hashed_id})
    MERGE (s)-[r:PLACED_AT]->(com)
    SET r.offer_date = row.offer_date
    """

    driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
    try:
        total = len(rows)
        batch_size = 200
        ingested = 0
        print(f"Prepared {total} anonymized placement records. Ingesting to Neo4j...")
        with driver.session() as session:
            for batch in chunked(rows, batch_size):
                session.execute_write(lambda tx: tx.run(query, rows=batch).consume())
                ingested += len(batch)
                print(f"Ingested {ingested}/{total} placement records...")
        print(f"Placement ingestion completed successfully. Total ingested: {total}")
    except Exception as exc:
        raise RuntimeError(f"Neo4j ingestion failed: {exc}") from exc
    finally:
        driver.close()


if __name__ == "__main__":
    main()
