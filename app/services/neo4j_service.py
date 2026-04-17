from typing import Any

from neo4j import GraphDatabase

from app.core.config import settings


class Neo4jAdvisorService:
    def __init__(self) -> None:
        auth: Any = None
        if settings.NEO4J_USER or settings.NEO4J_PASSWORD:
            auth = (settings.NEO4J_USER, settings.NEO4J_PASSWORD)

        self.driver = GraphDatabase.driver(settings.NEO4J_URI, auth=auth)

    def close(self) -> None:
        self.driver.close()

    def _run_query(self, query: str, **params: Any) -> list[dict[str, Any]]:
        try:
            with self.driver.session() as session:
                return session.run(query, **params).data()
        except Exception as exc:
            print(f"Neo4j query error: {exc}")
            return []

    def get_student_graph_profile(self, student_roll_number: str) -> dict[str, Any]:
        student_roll_number = (student_roll_number or "").strip().upper()
        if not student_roll_number:
            return {}

        query = """
        MATCH (s:Student {rollno: $student_roll_number})
        OPTIONAL MATCH (s)-[:HAS_SKILL]->(sk:Skill)
        OPTIONAL MATCH (s)-[t:TOOK]->(c:Course)
        OPTIONAL MATCH (s)-[:PLACED_AT]->(co:Company)
        RETURN
            s.rollno AS student_roll_number,
            s.spi AS spi,
            s.cpi AS cpi,
            s.status AS status,
            s.gender AS gender,
            s.hometown AS hometown,
            s.tenth_school AS tenth_school,
            s.tenth_year AS tenth_year,
            s.tenth_marks AS tenth_marks,
            s.twelfth_school AS twelfth_school,
            s.twelfth_year AS twelfth_year,
            s.twelfth_marks AS twelfth_marks,
            s.competitive_exam_rank AS competitive_exam_rank,
            collect(DISTINCT sk.name) AS skills,
            collect(DISTINCT {
                course_code: c.course_code,
                course_name: coalesce(c.name, t.course_name),
                grade: t.grade,
                numeric_weight: t.numeric_weight,
                semester: t.semester,
                credits: t.credits
            }) AS courses,
            collect(DISTINCT co.name) AS placed_companies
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
            "placed_companies": [name for name in row.get("placed_companies", []) if name],
        }

    def get_company_matches_for_skills(self, skills: list[str]) -> list[dict[str, Any]]:
        normalized_skills = sorted({str(skill).strip().lower() for skill in skills if str(skill).strip()})
        if not normalized_skills:
            return []

        query = """
        MATCH (c:Company)
        WHERE c.pre_requisite IS NOT NULL
        WITH c, toLower(coalesce(c.pre_requisite, "")) AS prereq_text
        WITH c, prereq_text,
             [skill IN $skills WHERE prereq_text CONTAINS skill] AS matched_skills
        WHERE size(matched_skills) > 0
        RETURN
            c.name AS company_name,
            c.role AS role,
            c.location AS location,
            c.ctc AS ctc_lpa,
            c.offer_type AS offer_type,
            c.pre_requisite AS pre_requisite,
            c.mtech_requirement_cgpa AS mtech_requirement_cgpa,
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
        normalized_skills = sorted({str(skill).strip().lower() for skill in skills if str(skill).strip()})
        normalized_courses = sorted(
            {str(code).strip().upper() for code in completed_course_codes if str(code).strip()}
        )

        query = """
        MATCH (p:Project)
        OPTIONAL MATCH (p)-[:REQUIRES_SKILL]->(sk:Skill)
        OPTIONAL MATCH (p)-[:REQUIRES_COURSE]->(c:Course)
        OPTIONAL MATCH (pr:Professor)-[:OFFERS_PROJECT]->(p)
        WITH
            p,
            collect(DISTINCT sk.name) AS project_skills,
            collect(DISTINCT c.course_code) AS required_courses,
            collect(DISTINCT pr.name) AS professors
        WITH
            p,
            professors,
            project_skills,
            required_courses,
            [skill IN project_skills WHERE toLower(skill) IN $skills] AS matched_skills,
            [code IN required_courses WHERE code IN $completed_course_codes] AS matched_courses
        WHERE size(matched_skills) > 0 OR size(matched_courses) > 0
        RETURN
            p.title AS project_title,
            p.type AS project_type,
            p.problem_statement AS problem_statement,
            p.application_process AS application_process,
            p.pre_requisite_cgpa AS pre_requisite_cgpa,
            p.project_outcome AS project_outcome,
            p.credits AS credits,
            professors,
            project_skills,
            required_courses,
            matched_skills,
            matched_courses,
            size(matched_skills) + size(matched_courses) AS match_score
        ORDER BY match_score DESC, project_title ASC
        """

        return self._run_query(
            query,
            skills=normalized_skills,
            completed_course_codes=normalized_courses,
        )

    def get_course_recommendation_context(
        self,
        completed_course_codes: list[str],
    ) -> list[dict[str, Any]]:
        normalized_courses = sorted(
            {str(code).strip().upper() for code in completed_course_codes if str(code).strip()}
        )

        query = """
        MATCH (c:Course)
        OPTIONAL MATCH (pre:Course)-[:PREREQUISITE_FOR]->(c)
        OPTIONAL MATCH (p:Professor)-[:TEACHES]->(c)
        WITH
            c,
            collect(DISTINCT pre.course_code) AS prerequisite_course_codes,
            collect(DISTINCT p.name) AS professors
        RETURN
            c.course_code AS course_code,
            c.name AS course_name,
            c.acronym AS course_acronym,
            c.credits AS credits,
            c.term AS term,
            c.prerequisites AS prerequisites_text,
            c.preferable_prerequisites AS preferable_prerequisites_text,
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

    def get_student_context(self, student_roll_number: str) -> str:
        profile = self.get_student_graph_profile(student_roll_number)
        if not profile:
            return f"No records found in the Knowledge Graph for Student ID: {student_roll_number}"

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


neo4j_service = Neo4jAdvisorService()
