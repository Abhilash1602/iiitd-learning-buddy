"""Export the Neo4j knowledge graph into a PyTorch Geometric HeteroData object.

This script connects to the local Neo4j instance, queries the full heterogeneous
graph schema used by the project, converts all node IDs to contiguous PyG indices,
builds feature tensors and edge tensors, and persists the result for downstream
GNN training or inference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from neo4j import GraphDatabase
from torch_geometric.data import HeteroData

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

NEO4J_URI = "bolt://localhost:7687"


def is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except Exception:
        pass
    if isinstance(value, str):
        text = value.strip()
        return text == "" or text.lower() in {"na", "n/a", "none", "null", "nan"}
    return False


def to_float(value: Any) -> float:
    if is_missing(value):
        return 0.0
    try:
        return float(value)
    except Exception:
        try:
            return float(str(value).strip())
        except Exception:
            return 0.0


def build_index_map(raw_ids: list[str]) -> tuple[dict[str, int], dict[str, str]]:
    forward = {raw_id: index for index, raw_id in enumerate(raw_ids)}
    reverse = {str(index): raw_id for raw_id, index in forward.items()}
    return forward, reverse


def fetch_rows(session: Any, query: str) -> list[dict[str, Any]]:
    return session.run(query).data()


def ordered_node_queries() -> dict[str, str]:
    return {
        "student": """
            MATCH (n:Student)
            RETURN elementId(n) AS raw_id,
                   n.rollno AS rollno,
                   n.cpi AS cpi,
                   n.spi AS spi,
                   n.tenth_marks AS tenth_marks,
                   n.twelfth_marks AS twelfth_marks
            ORDER BY coalesce(n.rollno, elementId(n))
        """,
        "course": """
            MATCH (n:Course)
            RETURN elementId(n) AS raw_id,
                   n.course_code AS course_code,
                   n.credits AS credits
            ORDER BY coalesce(n.course_code, elementId(n))
        """,
        "company": """
            MATCH (n:Company)
            RETURN elementId(n) AS raw_id,
                   n.name AS name
            ORDER BY coalesce(n.name, elementId(n))
        """,
        "skill": """
            MATCH (n:Skill)
            RETURN elementId(n) AS raw_id,
                   n.name AS name
            ORDER BY coalesce(n.name, elementId(n))
        """,
        "professor": """
            MATCH (n:Professor)
            RETURN elementId(n) AS raw_id,
                   n.name AS name
            ORDER BY coalesce(n.name, elementId(n))
        """,
        "project": """
            MATCH (n:Project)
            RETURN elementId(n) AS raw_id,
                   n.title AS title
            ORDER BY coalesce(n.title, elementId(n))
        """,
    }


def ordered_edge_queries() -> dict[tuple[str, str, str], str]:
    return {
        ("student", "took", "course"): """
            MATCH (s:Student)-[r:TOOK]->(c:Course)
            RETURN elementId(s) AS source_id,
                   elementId(c) AS target_id,
                   coalesce(r.numeric_weight, 0.0) AS numeric_weight
            ORDER BY coalesce(s.rollno, elementId(s)), coalesce(c.course_code, elementId(c))
        """,
        ("student", "placed_at", "company"): """
            MATCH (s:Student)-[:PLACED_AT]->(c:Company)
            RETURN elementId(s) AS source_id,
                   elementId(c) AS target_id
            ORDER BY coalesce(s.rollno, elementId(s)), coalesce(c.name, elementId(c))
        """,
        ("student", "has_skill", "skill"): """
            MATCH (s:Student)-[:HAS_SKILL]->(sk:Skill)
            RETURN elementId(s) AS source_id,
                   elementId(sk) AS target_id
            ORDER BY coalesce(s.rollno, elementId(s)), coalesce(sk.name, elementId(sk))
        """,
        ("professor", "teaches", "course"): """
            MATCH (p:Professor)-[:TEACHES]->(c:Course)
            RETURN elementId(p) AS source_id,
                   elementId(c) AS target_id
            ORDER BY coalesce(p.name, elementId(p)), coalesce(c.course_code, elementId(c))
        """,
        ("professor", "offers_project", "project"): """
            MATCH (p:Professor)-[:OFFERS_PROJECT]->(pr:Project)
            RETURN elementId(p) AS source_id,
                   elementId(pr) AS target_id
            ORDER BY coalesce(p.name, elementId(p)), coalesce(pr.title, elementId(pr))
        """,
        ("project", "requires_skill", "skill"): """
            MATCH (p:Project)-[:REQUIRES_SKILL]->(sk:Skill)
            RETURN elementId(p) AS source_id,
                   elementId(sk) AS target_id
            ORDER BY coalesce(p.title, elementId(p)), coalesce(sk.name, elementId(sk))
        """,
        ("project", "requires_course", "course"): """
            MATCH (p:Project)-[:REQUIRES_COURSE]->(c:Course)
            RETURN elementId(p) AS source_id,
                   elementId(c) AS target_id
            ORDER BY coalesce(p.title, elementId(p)), coalesce(c.course_code, elementId(c))
        """,
    }


def load_node_table(session: Any, query: str) -> list[dict[str, Any]]:
    return fetch_rows(session, query)


def build_feature_tensor(rows: list[dict[str, Any]], node_type: str) -> torch.Tensor:
    if node_type == "student":
        features = [
            [to_float(row.get("cpi")), to_float(row.get("spi")), to_float(row.get("tenth_marks")), to_float(row.get("twelfth_marks"))]
            for row in rows
        ]
        return torch.tensor(features, dtype=torch.float) if features else torch.empty((0, 4), dtype=torch.float)

    if node_type == "course":
        features = [[to_float(row.get("credits"))] for row in rows]
        return torch.tensor(features, dtype=torch.float) if features else torch.empty((0, 1), dtype=torch.float)

    feature_rows = [[1.0] for _ in rows]
    return torch.tensor(feature_rows, dtype=torch.float) if feature_rows else torch.empty((0, 1), dtype=torch.float)


def build_edge_tensors(
    rows: list[dict[str, Any]],
    source_map: dict[str, int],
    target_map: dict[str, int],
    include_edge_attr: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    edge_pairs: list[list[int]] = []
    edge_attr: list[list[float]] = []
    skipped = 0

    for row in rows:
        source_id = row.get("source_id")
        target_id = row.get("target_id")
        if source_id not in source_map or target_id not in target_map:
            skipped += 1
            continue

        edge_pairs.append([source_map[source_id], target_map[target_id]])
        if include_edge_attr:
            edge_attr.append([to_float(row.get("numeric_weight"))])

    if edge_pairs:
        edge_index = torch.tensor(edge_pairs, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    if include_edge_attr:
        if edge_attr:
            edge_tensor = torch.tensor(edge_attr, dtype=torch.float)
        else:
            edge_tensor = torch.empty((0, 1), dtype=torch.float)
        return edge_index, edge_tensor, skipped

    return edge_index, None, skipped


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    node_queries = ordered_node_queries()
    edge_queries = ordered_edge_queries()
    node_records: dict[str, list[dict[str, Any]]] = {}
    node_mappings: dict[str, dict[str, dict[str, Any]]] = {}

    driver = GraphDatabase.driver(NEO4J_URI, auth=None)
    try:
        driver.verify_connectivity()

        with driver.session() as session:
            existing_relationship_types = {
                row["relationshipType"]
                for row in session.run("CALL db.relationshipTypes() YIELD relationshipType RETURN relationshipType").data()
            }

            for node_type, query in node_queries.items():
                rows = load_node_table(session, query)
                node_records[node_type] = rows

                raw_ids = [row["raw_id"] for row in rows]
                forward_map, reverse_map = build_index_map(raw_ids)
                node_mappings[node_type] = {
                    "neo4j_to_pyg": forward_map,
                    "pyg_to_neo4j": reverse_map,
                }

            data = HeteroData()

            for node_type, rows in node_records.items():
                data[node_type].x = build_feature_tensor(rows, node_type)

            for edge_type, query in edge_queries.items():
                source_type, relation_type, target_type = edge_type
                if relation_type.upper() in existing_relationship_types:
                    rows = fetch_rows(session, query)
                else:
                    rows = []
                    print(f"Relationship type {relation_type.upper()} does not exist; using an empty tensor for {edge_type}")

                source_map = node_mappings[source_type]["neo4j_to_pyg"]
                target_map = node_mappings[target_type]["neo4j_to_pyg"]
                edge_index, edge_attr, skipped = build_edge_tensors(
                    rows,
                    source_map,
                    target_map,
                    include_edge_attr=(relation_type == "took"),
                )

                data[edge_type].edge_index = edge_index
                if edge_attr is not None:
                    data[edge_type].edge_attr = edge_attr

                if skipped:
                    print(f"Skipped {skipped} unmatched edges for {edge_type}")

        torch.save(data, PROCESSED_DIR / "hetero_graph.pt")

        json_ready_mappings = {
            node_type: {
                "neo4j_to_pyg": mapping["neo4j_to_pyg"],
                "pyg_to_neo4j": mapping["pyg_to_neo4j"],
            }
            for node_type, mapping in node_mappings.items()
        }
        with (PROCESSED_DIR / "id_mappings.json").open("w", encoding="utf-8") as handle:
            json.dump(json_ready_mappings, handle, indent=2, ensure_ascii=False)

        print("Saved HeteroData to:", PROCESSED_DIR / "hetero_graph.pt")
        print("Saved ID mappings to:", PROCESSED_DIR / "id_mappings.json")

        print("Node tensor shapes:")
        print("student.x:", data["student"].x.shape)
        print("course.x:", data["course"].x.shape)
        print("company.x:", data["company"].x.shape)
        print("skill.x:", data["skill"].x.shape)
        print("professor.x:", data["professor"].x.shape)
        print("project.x:", data["project"].x.shape)

        print("Edge tensor shapes:")
        print("student-took-course.edge_index:", data[("student", "took", "course")].edge_index.shape)
        print("student-took-course.edge_attr:", data[("student", "took", "course")].edge_attr.shape)
        print("student-placed_at-company.edge_index:", data[("student", "placed_at", "company")].edge_index.shape)
        print("student-has_skill-skill.edge_index:", data[("student", "has_skill", "skill")].edge_index.shape)
        print("professor-teaches-course.edge_index:", data[("professor", "teaches", "course")].edge_index.shape)
        print("professor-offers_project-project.edge_index:", data[("professor", "offers_project", "project")].edge_index.shape)
        print("project-requires_skill-skill.edge_index:", data[("project", "requires_skill", "skill")].edge_index.shape)
        print("project-requires_course-course.edge_index:", data[("project", "requires_course", "course")].edge_index.shape)
    finally:
        driver.close()


if __name__ == "__main__":
    main()