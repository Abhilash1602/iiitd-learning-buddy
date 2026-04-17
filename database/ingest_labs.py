"""
Ingest project opportunities into Neo4j.

Input CSV: data/processed/project_opportunities.csv

Creates and links:
- (:Professor {name})
- (:ProjectOpportunity {filename})
- (:Skill {name})

Relationships:
- (Professor)-[:OFFERS_PROJECT]->(ProjectOpportunity)
- (ProjectOpportunity)-[:REQUIRES_SKILL]->(Skill)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List

import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase


ROOT_DIR = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT_DIR / "data" / "processed" / "project_opportunities.csv"
ENV_PATH = ROOT_DIR / ".env"


def chunked(items: List[dict], chunk_size: int) -> Iterable[List[dict]]:
	"""Yield fixed-size chunks from a list."""
	for idx in range(0, len(items), chunk_size):
		yield items[idx : idx + chunk_size]


def is_missing(value: object) -> bool:
	"""Return True for null/blank/'NA' values."""
	if value is None:
		return True
	if isinstance(value, float) and pd.isna(value):
		return True
	text = str(value).strip()
	return not text or text.upper() in {"NA", "N/A", "NONE", "NULL", "NAN"}


def split_csv_values(value: object) -> List[str]:
	"""Split comma-separated values and return unique, cleaned items."""
	if is_missing(value):
		return []

	cleaned: List[str] = []
	seen = set()
	for token in str(value).split(","):
		item = token.strip()
		if not item:
			continue
		item_key = item.lower()
		if item_key in seen:
			continue
		seen.add(item_key)
		cleaned.append(item)
	return cleaned


def main() -> None:
	load_dotenv(dotenv_path=ENV_PATH)
	neo4j_uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
	neo4j_user = os.getenv("NEO4J_USER", "neo4j")
	neo4j_password = os.getenv("NEO4J_PASSWORD", "")

	if not CSV_PATH.exists():
		raise FileNotFoundError(f"Processed projects CSV not found: {CSV_PATH}")

	print(f"Reading project opportunities CSV from: {CSV_PATH}")
	df = pd.read_csv(CSV_PATH).fillna("")

	required_columns = [
		"Filename",
		"Professors Name",
		"Project Type",
		"Project Title",
		"Problem Statement",
		"Technical Skills",
		"Project Outcome",
		"Credits",
	]
	missing_columns = [col for col in required_columns if col not in df.columns]
	if missing_columns:
		raise ValueError(
			f"Missing required columns: {missing_columns}. Available columns: {list(df.columns)}"
		)

	rows: List[dict] = []
	skipped_rows = 0

	for _, row in df.iterrows():
		filename = str(row["Filename"]).strip()
		professors_raw = row["Professors Name"]

		# Skip invalid rows per requirement.
		if is_missing(filename) or is_missing(professors_raw):
			skipped_rows += 1
			continue

		professors = split_csv_values(professors_raw)
		if not professors:
			skipped_rows += 1
			continue

		skills = split_csv_values(row["Technical Skills"])

		rows.append(
			{
				"filename": filename,
				"title": str(row["Project Title"]).strip(),
				"project_type": str(row["Project Type"]).strip(),
				"problem_statement": str(row["Problem Statement"]).strip(),
				"outcome": str(row["Project Outcome"]).strip(),
				"credits": str(row["Credits"]).strip(),
				"professors": professors,
				"skills": skills,
			}
		)

	if not rows:
		print("No valid project-opportunity rows found. Nothing to ingest.")
		return

	query = """
	UNWIND $rows AS row
	MERGE (p:ProjectOpportunity {filename: row.filename})
	SET p.title = row.title,
		p.type = row.project_type,
		p.problem_statement = row.problem_statement,
		p.outcome = row.outcome,
		p.credits = row.credits
	WITH p, row
	UNWIND row.professors AS prof_name
	  MERGE (prof:Professor {name: prof_name})
	  MERGE (prof)-[:OFFERS_PROJECT]->(p)
	WITH p, row
	UNWIND row.skills AS skill_name
	  MERGE (s:Skill {name: skill_name})
	  MERGE (p)-[:REQUIRES_SKILL]->(s)
	"""

	driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
	try:
		total = len(rows)
		batch_size = 200
		ingested = 0

		print(
			f"Prepared {total} valid rows (skipped {skipped_rows} invalid row(s)). "
			"Ingesting to Neo4j..."
		)

		with driver.session() as session:
			for batch in chunked(rows, batch_size):
				session.execute_write(lambda tx: tx.run(query, rows=batch).consume())
				ingested += len(batch)
				print(f"Ingested {ingested}/{total} project rows...")

		print("Project opportunities ingestion completed successfully.")
	finally:
		driver.close()


if __name__ == "__main__":
	main()


