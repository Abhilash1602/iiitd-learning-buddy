import logging
import time
from typing import Any

from neo4j import GraphDatabase

from app.core.config import settings
from app.services.data_normalizer import has_word

logger = logging.getLogger(__name__)

# After a failed connection, wait this long before trying Neo4j again, so a
# missing database costs one timeout instead of one per query.
_RETRY_AFTER_SECONDS = 60


class Neo4jAdvisorService:
    """Read-only access to the institutional knowledge graph.

    Degrades gracefully: when Neo4j is disabled or unreachable every query
    returns an empty result and the advisor answers from the knowledge pack.
    """

    def __init__(self) -> None:
        self.driver = None
        self.connected = False
        self._last_failure = 0.0

    def _connect(self) -> bool:
        if self.connected and self.driver is not None:
            return True
        if not settings.NEO4J_ENABLED:
            return False
        if self._last_failure and time.monotonic() - self._last_failure < _RETRY_AFTER_SECONDS:
            return False

        auth: Any = None
        if settings.NEO4J_USER or settings.NEO4J_PASSWORD:
            auth = (settings.NEO4J_USER, settings.NEO4J_PASSWORD)
        try:
            driver = GraphDatabase.driver(
                settings.NEO4J_URI, auth=auth, connection_timeout=5, max_connection_pool_size=10
            )
            driver.verify_connectivity()
        except Exception as exc:
            self._last_failure = time.monotonic()
            logger.warning("Neo4j unavailable at %s (%s); continuing without graph context",
                           settings.NEO4J_URI, type(exc).__name__)
            return False
        self.driver = driver
        self.connected = True
        return True

    def is_available(self) -> bool:
        return self._connect()

    def close(self) -> None:
        if self.driver is not None:
            try:
                self.driver.close()
            finally:
                self.driver = None
                self.connected = False

    def _run_query(self, query: str, **params: Any) -> list[dict[str, Any]]:
        if not self._connect():
            return []
        try:
            with self.driver.session() as session:
                return session.run(query, **params).data()
        except Exception as exc:
            logger.warning("Neo4j query error: %s", exc)
            if "ServiceUnavailable" in type(exc).__name__:
                self.connected = False
                self._last_failure = time.monotonic()
            return []

    def get_student_graph_profile(self, student_roll_number: str) -> dict[str, Any]:
        student_roll_number = (student_roll_number or "").strip().upper()
        if not student_roll_number:
            return {}

        query = """
        MATCH (s:Student)
        WITH s, properties(s) AS sprops
        WHERE toUpper(trim(coalesce(sprops['rollno'], sprops['roll_number'], ''))) = $student_roll_number
        OPTIONAL MATCH (s)-[:HAS_SKILL]->(sk:Skill)
        OPTIONAL MATCH (s)-[t:TOOK]->(c:Course)
        OPTIONAL MATCH (s)-[:PLACED_AT]->(co:Company)
        RETURN
            coalesce(sprops['rollno'], sprops['roll_number']) AS student_roll_number,
            sprops['spi'] AS spi,
            sprops['cpi'] AS cpi,
            sprops['status'] AS status,
            sprops['gender'] AS gender,
            sprops['hometown'] AS hometown,
            sprops['tenth_school'] AS tenth_school,
            sprops['tenth_year'] AS tenth_year,
            sprops['tenth_marks'] AS tenth_marks,
            sprops['twelfth_school'] AS twelfth_school,
            sprops['twelfth_year'] AS twelfth_year,
            sprops['twelfth_marks'] AS twelfth_marks,
            sprops['competitive_exam_rank'] AS competitive_exam_rank,
            collect(DISTINCT sk.name) AS skills,
            collect(DISTINCT {
                course_code: coalesce(properties(c)['course_code'], properties(c)['code']),
                course_name: coalesce(
                    properties(c)['name'],
                    properties(c)['course_name'],
                    properties(t)['course_name']
                ),
                grade: properties(t)['grade'],
                numeric_weight: properties(t)['numeric_weight'],
                semester: properties(t)['semester'],
                credits: coalesce(properties(t)['credits'], properties(c)['credits'])
            }) AS courses,
            collect(DISTINCT properties(co)['name']) AS placed_companies
        """

        rows = self._run_query(query, student_roll_number=student_roll_number)
        if not rows:
            return {}

        row = rows[0]

        courses = [
            course
            for course in row.get("courses", [])
            if isinstance(course, dict) and course.get("course_code")
        ]

        return {
            "student_roll_number": row.get("student_roll_number", ""),
            "spi": row.get("spi"),
            "cpi": row.get("cpi"),
            "status": row.get("status"),
            "gender": row.get("gender"),
            "hometown": row.get("hometown"),
            "tenth_school": row.get("tenth_school"),
            "tenth_year": row.get("tenth_year"),
            "tenth_marks": row.get("tenth_marks"),
            "twelfth_school": row.get("twelfth_school"),
            "twelfth_year": row.get("twelfth_year"),
            "twelfth_marks": row.get("twelfth_marks"),
            "competitive_exam_rank": row.get("competitive_exam_rank"),
            "skills": [skill for skill in row.get("skills", []) if skill],
            "courses": courses,
            "placed_companies": [
                name for name in row.get("placed_companies", []) if name
            ],
        }

    def get_company_matches_for_skills(self, skills: list[str]) -> list[dict[str, Any]]:
        normalized_skills = sorted(
            {str(skill).strip().lower() for skill in skills if str(skill).strip()}
        )
        if not normalized_skills:
            return []

        query = """
        MATCH (c:Company)
        WITH properties(c) AS cprops
        WITH
            cprops,
            coalesce(
                cprops['pre_requisite'],
                cprops['prerequisite'],
                cprops['prerequisites'],
                cprops['requirements'],
                cprops['requirement'],
                cprops['job_description'],
                cprops['description'],
                ''
            ) AS prereq_text_raw
        WITH
            cprops,
            prereq_text_raw,
            toLower(prereq_text_raw) AS prereq_text
        WHERE prereq_text <> ''
        WITH
            cprops,
            prereq_text_raw,
            [skill IN $skills WHERE prereq_text CONTAINS skill] AS matched_skills
        WHERE size(matched_skills) > 0
        RETURN
            cprops['name'] AS company_name,
            cprops['role'] AS role,
            cprops['location'] AS location,
            cprops['ctc'] AS ctc_lpa,
            cprops['offer_type'] AS offer_type,
            prereq_text_raw AS pre_requisite,
            cprops['mtech_requirement_cgpa'] AS mtech_requirement_cgpa,
            matched_skills,
            size(matched_skills) AS match_score
        ORDER BY match_score DESC, company_name ASC
        """

        return self._run_query(query, skills=normalized_skills)

    def get_project_matches_for_profile(
        self,
        skills: list[str],
        completed_course_codes: list[str],
    ) -> list[dict[str, Any]]:
        normalized_skills = sorted(
            {str(skill).strip().lower() for skill in skills if str(skill).strip()}
        )
        normalized_courses = sorted(
            {
                str(code).strip().upper()
                for code in completed_course_codes
                if str(code).strip()
            }
        )

        if not normalized_skills and not normalized_courses:
            return []

        query = """
        MATCH (p)
        WHERE any(label IN labels(p) WHERE label IN ['Project', 'ProjectOpportunity'])
        WITH p, properties(p) AS pprops

        OPTIONAL MATCH (p)-[skill_rel]->(sk:Skill)
        WHERE type(skill_rel) = 'REQUIRES_SKILL'
        WITH
            p,
            pprops,
            collect(DISTINCT properties(sk)['name']) AS raw_project_skills

        OPTIONAL MATCH (p)-[course_rel]->(c:Course)
        WHERE type(course_rel) = 'REQUIRES_COURSE'
        WITH
            p,
            pprops,
            raw_project_skills,
            collect(DISTINCT coalesce(properties(c)['course_code'], properties(c)['code'])) AS raw_required_courses

        OPTIONAL MATCH (pr:Professor)-[offers_rel]->(p)
        WHERE type(offers_rel) = 'OFFERS_PROJECT'
        WITH
            pprops,
            labels(p) AS project_labels,
            collect(DISTINCT properties(pr)['name']) AS raw_professors,
            raw_project_skills,
            raw_required_courses

        WITH
            pprops,
            project_labels,
            [name IN raw_professors WHERE name IS NOT NULL AND trim(name) <> ''] AS professors,
            [skill IN raw_project_skills WHERE skill IS NOT NULL AND trim(skill) <> ''] AS project_skills,
            [code IN raw_required_courses WHERE code IS NOT NULL AND trim(code) <> ''] AS required_courses

        WITH
            pprops,
            project_labels,
            professors,
            project_skills,
            required_courses,
            [skill IN project_skills WHERE toLower(skill) IN $skills] AS matched_skills,
            [code IN required_courses WHERE code IN $completed_course_codes] AS matched_courses

        WHERE size(matched_skills) > 0 OR size(matched_courses) > 0

        RETURN
            coalesce(pprops['title'], pprops['filename'], 'Untitled Project') AS project_title,
            coalesce(pprops['type'], pprops['project_type']) AS project_type,
            coalesce(pprops['problem_statement'], pprops['problem'], '') AS problem_statement,
            coalesce(pprops['application_process'], '') AS application_process,
            pprops['pre_requisite_cgpa'] AS pre_requisite_cgpa,
            coalesce(pprops['project_outcome'], pprops['outcome'], '') AS project_outcome,
            pprops['credits'] AS credits,
            project_labels,
            professors,
            project_skills,
            required_courses,
            matched_skills,
            matched_courses,
            size(matched_skills) + size(matched_courses) AS match_score
        ORDER BY match_score DESC, project_title ASC
        """

        rows = self._run_query(
            query,
            skills=normalized_skills,
            completed_course_codes=normalized_courses,
        )

        cleaned_rows: list[dict[str, Any]] = []
        for row in rows:
            cleaned_rows.append(
                {
                    "project_title": row.get("project_title", ""),
                    "project_type": row.get("project_type"),
                    "problem_statement": row.get("problem_statement"),
                    "application_process": row.get("application_process"),
                    "pre_requisite_cgpa": row.get("pre_requisite_cgpa"),
                    "project_outcome": row.get("project_outcome"),
                    "credits": row.get("credits"),
                    "project_labels": [
                        label for label in row.get("project_labels", []) if label
                    ],
                    "professors": [
                        name for name in row.get("professors", []) if name
                    ],
                    "project_skills": [
                        skill for skill in row.get("project_skills", []) if skill
                    ],
                    "required_courses": [
                        code for code in row.get("required_courses", []) if code
                    ],
                    "matched_skills": [
                        skill for skill in row.get("matched_skills", []) if skill
                    ],
                    "matched_courses": [
                        code for code in row.get("matched_courses", []) if code
                    ],
                    "match_score": row.get("match_score", 0),
                }
            )

        return cleaned_rows

    def get_course_recommendation_context(
        self,
        completed_course_codes: list[str],
    ) -> list[dict[str, Any]]:
        normalized_courses = sorted(
            {str(code).strip().upper() for code in completed_course_codes if str(code).strip()}
        )

        query = """
        MATCH (c:Course)
        WITH c, properties(c) AS cprops
        OPTIONAL MATCH (pre:Course)-[:PREREQUISITE_FOR]->(c)
        OPTIONAL MATCH (p:Professor)-[:TEACHES]->(c)
        WITH
            cprops,
            collect(DISTINCT coalesce(properties(pre)['course_code'], properties(pre)['code'])) AS raw_prerequisite_course_codes,
            collect(DISTINCT properties(p)['name']) AS raw_professors
        WITH
            cprops,
            [code IN raw_prerequisite_course_codes WHERE code IS NOT NULL AND trim(code) <> ''] AS prerequisite_course_codes,
            [name IN raw_professors WHERE name IS NOT NULL AND trim(name) <> ''] AS professors
        RETURN
            coalesce(cprops['course_code'], cprops['code']) AS course_code,
            coalesce(cprops['name'], cprops['course_name']) AS course_name,
            cprops['acronym'] AS course_acronym,
            cprops['credits'] AS credits,
            cprops['term'] AS term,
            coalesce(cprops['prerequisites'], cprops['prerequisites_text']) AS prerequisites_text,
            coalesce(
                cprops['preferable_prerequisites'],
                cprops['preferable_prerequisites_text']
            ) AS preferable_prerequisites_text,
            prerequisite_course_codes,
            professors,
            CASE
                WHEN size(prerequisite_course_codes) = 0 THEN true
                WHEN all(code IN prerequisite_course_codes WHERE code IN $completed_course_codes) THEN true
                ELSE false
            END AS prerequisites_satisfied
        ORDER BY prerequisites_satisfied DESC, course_code ASC
        """

        return self._run_query(query, completed_course_codes=normalized_courses)

    def get_program_rule_context(self, program_scope: str) -> dict[str, Any]:
        normalized_program_scope = str(program_scope or "UNKNOWN").strip().upper()
        if not normalized_program_scope or normalized_program_scope == "UNKNOWN":
            return {}

        program_keys = {
            normalized_program_scope,
            {
                "CSE_AI": "MTECH_CSE_AI",
                "CSE_GEN": "MTECH_CSE_GEN",
                "MTECH_RESEARCH_CSE": "MTECH_RESEARCH_CSE",
            }.get(normalized_program_scope, normalized_program_scope),
        }

        program_query = """
        MATCH (p)
        WHERE 'Program' IN labels(p)
          AND any(key IN $program_keys WHERE key IN [
            coalesce(properties(p)['program_scope'], ''),
            coalesce(properties(p)['scope'], ''),
            coalesce(properties(p)['program_code'], ''),
            coalesce(properties(p)['code'], '')
        ])
        OPTIONAL MATCH (p)-[track_rel]->(t)
        WHERE type(track_rel) = 'ALLOWS_TRACK' AND 'TrackOption' IN labels(t)
        OPTIONAL MATCH (p)-[bucket_rel]->(b)
        WHERE type(bucket_rel) = 'REQUIRES_BUCKET' AND 'RequirementBucket' IN labels(b)
        OPTIONAL MATCH (pol)-[policy_rel]->(p)
        WHERE type(policy_rel) = 'APPLIES_TO_PROGRAM' AND 'Policy' IN labels(pol)
        RETURN
            coalesce(properties(p)['program_scope'], properties(p)['scope'], properties(p)['code']) AS program_scope,
            coalesce(properties(p)['program_code'], properties(p)['code']) AS program_code,
            coalesce(properties(p)['program_name'], properties(p)['name']) AS program_name,
            collect(DISTINCT {
                track_option: coalesce(properties(t)['track_option'], properties(t)['code']),
                track_name: coalesce(properties(t)['track_name'], properties(t)['name']),
                notes: properties(t)['notes']
            }) AS tracks,
            collect(DISTINCT {
                bucket_code: coalesce(properties(b)['bucket_code'], properties(b)['code']),
                bucket_name: coalesce(properties(b)['bucket_name'], properties(b)['name']),
                bucket_type: properties(b)['bucket_type'],
                minimum_credits: properties(b)['minimum_credits'],
                notes: properties(b)['notes']
            }) AS buckets,
            collect(DISTINCT {
                policy_code: coalesce(properties(pol)['policy_code'], properties(pol)['code']),
                policy_name: coalesce(properties(pol)['policy_name'], properties(pol)['name']),
                policy_scope: properties(pol)['policy_scope'],
                notes: properties(pol)['notes']
            }) AS policies
        LIMIT 1
        """

        bucket_course_query = """
        MATCH (p)-[bucket_rel]->(b)<-[satisfies_rel]-(c)
        WHERE 'Program' IN labels(p)
          AND 'RequirementBucket' IN labels(b)
          AND 'Course' IN labels(c)
          AND type(bucket_rel) = 'REQUIRES_BUCKET'
          AND type(satisfies_rel) = 'SATISFIES_BUCKET'
          AND any(key IN $program_keys WHERE key IN [
            coalesce(properties(p)['program_scope'], ''),
            coalesce(properties(p)['scope'], ''),
            coalesce(properties(p)['program_code'], ''),
            coalesce(properties(p)['code'], '')
        ])
        RETURN
            coalesce(properties(b)['bucket_code'], properties(b)['code']) AS bucket_code,
            coalesce(properties(b)['bucket_name'], properties(b)['name']) AS bucket_name,
            coalesce(properties(c)['course_code'], properties(c)['code']) AS course_code,
            coalesce(properties(c)['name'], properties(c)['course_name']) AS course_name,
            properties(c)['term'] AS term
        ORDER BY bucket_code ASC, course_code ASC
        """

        program_rows = self._run_query(program_query, program_keys=sorted(program_keys))
        if not program_rows:
            return {}

        row = program_rows[0]
        bucket_course_rows = self._run_query(
            bucket_course_query,
            program_keys=sorted(program_keys),
        )

        return {
            "program_scope": row.get("program_scope", normalized_program_scope),
            "program_code": row.get("program_code"),
            "program_name": row.get("program_name"),
            "tracks": [
                track
                for track in row.get("tracks", [])
                if isinstance(track, dict)
                and (
                    track.get("track_option")
                    or track.get("track_name")
                )
            ],
            "buckets": [
                bucket
                for bucket in row.get("buckets", [])
                if isinstance(bucket, dict)
                and (
                    bucket.get("bucket_code")
                    or bucket.get("bucket_name")
                )
            ],
            "policies": [
                policy
                for policy in row.get("policies", [])
                if isinstance(policy, dict)
                and (
                    policy.get("policy_code")
                    or policy.get("policy_name")
                )
            ],
            "bucket_course_rows": [
                bucket_row
                for bucket_row in bucket_course_rows
                if isinstance(bucket_row, dict)
                and bucket_row.get("course_code")
            ],
        }

    def get_pathway_planner_context(
        self,
        program_scope: str,
        target_mode: str,
    ) -> dict[str, Any]:
        normalized_program_scope = str(program_scope or "UNKNOWN").strip().upper()
        normalized_target_mode = str(target_mode or "placement").strip().lower()

        course_query = """
        MATCH (c:Course)
        WITH c, properties(c) AS cprops
        OPTIONAL MATCH (pre:Course)-[pr_rel]->(c)
        WHERE type(pr_rel) IN ['PREREQUISITE', 'PREREQUISITE_FOR']
        WITH
            cprops,
            collect(
                DISTINCT coalesce(properties(pre)['course_code'], properties(pre)['code'])
            ) AS raw_prerequisite_course_codes
        WITH
            cprops,
            [code IN raw_prerequisite_course_codes WHERE code IS NOT NULL AND trim(code) <> '']
                AS prerequisite_course_codes
        RETURN
            coalesce(cprops['course_code'], cprops['code']) AS course_code,
            coalesce(cprops['name'], cprops['course_name']) AS course_name,
            cprops['term'] AS term,
            cprops['credits'] AS credits,
            prerequisite_course_codes,
            coalesce(
                cprops['bucket'],
                cprops['category'],
                cprops['program_bucket'],
                ''
            ) AS category_hint
        ORDER BY course_code ASC
        """

        project_query = """
        MATCH (p)
        WHERE any(label IN labels(p) WHERE label IN ['Project', 'ProjectOpportunity'])
        WITH p, properties(p) AS pprops
        OPTIONAL MATCH (p)-[req_rel]->(c:Course)
        WHERE type(req_rel) = 'REQUIRES_COURSE'
        WITH
            pprops,
            collect(
                DISTINCT coalesce(properties(c)['course_code'], properties(c)['code'])
            ) AS raw_required_course_codes
        WITH
            pprops,
            [code IN raw_required_course_codes WHERE code IS NOT NULL AND trim(code) <> '']
                AS required_course_codes
        RETURN
            coalesce(pprops['title'], pprops['filename'], 'Untitled Project') AS title,
            coalesce(pprops['type'], pprops['project_type'], '') AS project_type,
            required_course_codes
        ORDER BY title ASC
        """

        course_rows = self._run_query(course_query)
        project_rows = self._run_query(project_query)
        if not course_rows:  # Neo4j off or empty: same shape from the knowledge pack
            course_rows, fallback_projects = _pack_pathway_rows(normalized_program_scope)
            project_rows = project_rows or fallback_projects

        def normalize_term(term_value: Any) -> str | None:
            normalized = str(term_value or "").strip().lower()
            if "monsoon" in normalized:
                return "monsoon"
            if "winter" in normalized:
                return "winter"
            return None

        def infer_course_group_hint(course_name: Any, category_hint: Any) -> str:
            combined = " ".join(
                [
                    str(course_name or "").strip().lower(),
                    str(category_hint or "").strip().lower(),
                ]
            )
            if "thesis" in combined:
                return "thesis"
            if "capstone" in combined:
                return "capstone"
            if "elective" in combined:
                return "elective"
            return "core_course"

        def infer_project_group_hint(project_type: Any, project_title: Any) -> str:
            combined = " ".join(
                [
                    str(project_type or "").strip().lower(),
                    str(project_title or "").strip().lower(),
                ]
            )
            if "thesis" in combined:
                return "thesis"
            if "capstone" in combined or has_word(combined, "ip"):
                return "capstone"
            return "project"

        def term_sort_key(term_value: str | None) -> int:
            if term_value == "monsoon":
                return 0
            if term_value == "winter":
                return 1
            return 2

        courses: list[dict[str, Any]] = []
        for row in course_rows:
            course_code = str(row.get("course_code") or "").strip().upper()
            course_name = str(row.get("course_name") or "").strip()
            if not course_code and not course_name:
                continue

            normalized_term = normalize_term(row.get("term"))
            prerequisite_course_codes = sorted(
                {
                    str(code or "").strip().upper()
                    for code in row.get("prerequisite_course_codes", [])
                    if str(code or "").strip()
                }
            )
            category_hint = str(row.get("category_hint") or "").strip()

            courses.append(
                {
                    "course_code": course_code,
                    "name": course_name,
                    "term": normalized_term,
                    "credits": row.get("credits"),
                    "prerequisite_course_codes": prerequisite_course_codes,
                    "category_hint": category_hint,
                    "group_hint": infer_course_group_hint(course_name, category_hint),
                }
            )

        # Courses that count toward this track's requirement buckets come first,
        # so the 28-course window is about the student's own programme.
        from app.services.advisor_tools import bucket_membership

        track_codes: set[str] = set()
        if normalized_program_scope in {"CSE_GEN", "CSE_AI"}:
            for codes in bucket_membership(normalized_program_scope).values():
                track_codes.update(codes)

        courses.sort(
            key=lambda row: (
                row.get("course_code", "") not in track_codes,
                not str(row.get("course_code", "")).startswith(("CSE", "ECE", "DES", "MTH")),
                term_sort_key(row.get("term")),
                row.get("course_code", ""),
                row.get("name", ""),
            )
        )

        projects: list[dict[str, Any]] = []
        for row in project_rows:
            title = str(row.get("title") or "").strip()
            if not title:
                continue

            project_type = str(row.get("project_type") or "").strip()
            required_course_codes = sorted(
                {
                    str(code or "").strip().upper()
                    for code in row.get("required_course_codes", [])
                    if str(code or "").strip()
                }
            )

            projects.append(
                {
                    "title": title,
                    "type": project_type,
                    "required_course_codes": required_course_codes,
                    "group_hint": infer_project_group_hint(project_type, title),
                }
            )

        return {
            "program_scope": normalized_program_scope,
            "target_mode": normalized_target_mode,
            "milestone_templates": {
                "program_start": "M.Tech CSE Start",
                "program_tracks": (
                    ["AI Specialization", "CSE General (fallback)"]
                    if normalized_program_scope == "CSE_AI"
                    else ["CSE General"]
                    if normalized_program_scope == "CSE_GEN"
                    else ["CSE General", "AI Specialization"]
                ),
                "placement_goal": "Placement Goal",
                "research_goal": "Research Goal",
            },
            "courses": courses[:28],
            "projects": projects[:12],
        }

    def get_student_context(self, student_roll_number: str) -> str:
        profile = self.get_student_graph_profile(student_roll_number)
        if not profile:
            return (
                f"No records found in the Knowledge Graph for Student ID: "
                f"{student_roll_number}"
            )

        context_parts = [f"### Knowledge Graph Profile for {student_roll_number.strip().upper()} ###"]

        if profile.get("cpi") is not None:
            context_parts.append(f"- Current CPI: {profile['cpi']}")

        if profile.get("spi") is not None:
            context_parts.append(f"- Last SPI: {profile['spi']}")

        if profile.get("tenth_marks") is not None:
            context_parts.append(f"- 10th Marks: {profile['tenth_marks']}")

        if profile.get("twelfth_marks") is not None:
            context_parts.append(f"- 12th Marks: {profile['twelfth_marks']}")

        skills = profile.get("skills", [])
        if skills:
            context_parts.append(f"- Technical Skills: {', '.join(skills)}")

        courses = profile.get("courses", [])
        if courses:
            course_list = ", ".join(
                f"{course['course_code']} ({course.get('grade', 'N/A')})"
                for course in courses
                if course.get("course_code")
            )
            context_parts.append(f"- Coursework History: {course_list}")

        companies = profile.get("placed_companies", [])
        if companies:
            context_parts.append(f"- Placement Outcomes: {', '.join(companies)}")

        return "\n".join(context_parts)


def _pack_pathway_rows(program_scope: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pathway course/project rows built from the knowledge pack instead of Neo4j."""
    from app.services import advisor_tools, knowledge_pack

    bucket_of: dict[str, str] = {}
    if program_scope in {"CSE_GEN", "CSE_AI"}:
        for bucket, codes in advisor_tools.bucket_membership(program_scope).items():
            for code in codes:
                bucket_of.setdefault(code, bucket)

    course_rows = []
    for code, course in advisor_tools.course_catalog().items():
        if code != course["course_code"]:
            continue  # cross-listed alias
        pg_codes = [c for c in course["all_codes"] if advisor_tools._level(c) >= 500]
        if not pg_codes:
            continue  # postgraduate courses only
        course_rows.append({
            "course_code": next((c for c in pg_codes if c.startswith("CSE")), pg_codes[0]),
            "course_name": course["course_name"],
            "term": "/".join(course["terms"]),
            "credits": course["credits"],
            "prerequisite_course_codes": course["prerequisite_codes"],
            "category_hint": next((bucket_of[c] for c in course["all_codes"] if c in bucket_of), ""),
        })

    project_rows = []
    try:
        for _, row in knowledge_pack.read_csv("project_list.csv").iterrows():
            title = str(row.get("Project Title", "") or "").strip()
            if title:
                project_rows.append({
                    "title": title,
                    "project_type": str(row.get("Project Type", "") or "").strip(),
                    "required_course_codes": advisor_tools.expand_course_codes(row.get("Prequisite Course", "")),
                })
    except Exception as error:
        logger.warning("Project list unavailable for pathway fallback: %s", error)
    return course_rows, project_rows


neo4j_service = Neo4jAdvisorService()
