import json


def build_pathway_planner_prompt(
    user_query: str,
    query_context: dict,
    pathway_context: dict,
) -> str:
    output_schema = {
        "kind": "pathway_graph",
        "title": "",
        "summary": "",
        "root_node_id": "Start",
        "nodes": [
            {
                "id": "Start",
                "label": "M.Tech CSE Start",
                "group": "milestone",
            },
            {
                "id": "COURSE_CSE643",
                "label": "CSE643: Artificial Intelligence",
                "group": "core_course",
                "term": "monsoon",
            },
        ],
        "edges": [
            {
                "from": "Start",
                "to": "COURSE_CSE643",
                "label": "Monsoon Sem",
                "kind": "term_flow",
            }
        ],
    }

    return f"""
You are the Pathway Planner agent for an IIIT-Delhi M.Tech advisor.

Task:
Convert the provided academic pathway context into a strict directed graph JSON.

Return only valid JSON matching this schema:
{json.dumps(output_schema, indent=2)}

Rules:
1. Return JSON only. No markdown.
2. Use only the provided nodes/relationships and safe inferred milestone nodes.
3. Do not invent courses or prerequisites.
4. For v1, build a generic fresh-student branching tree with:
   - Start
   - Program branch
   - term-wise course progression
   - project/capstone/thesis branch
   - final goal branch
5. Allowed groups only:
   milestone, program_track, core_course, elective, project, capstone, thesis, career_goal, research_goal
6. Allowed edge kinds only:
   branch, term_flow, prerequisite, requires_course, next_step
7. Node ids must be unique and stable.
8. Use `from` and `to` keys for edges.
9. Prefer concise labels and a compact graph that is easy to visualize.
10. Only use project or thesis nodes when they are supported by the provided context.
11. Use real course codes and course names from the provided context exactly as given.
12. Do not copy placeholder ids, placeholder labels, or sample values from the schema example.

User query:
{user_query}

User intent:
{json.dumps(query_context, indent=2)}

Normalized Neo4j pathway context:
{json.dumps(pathway_context, indent=2)}

Return only JSON.
""".strip()
