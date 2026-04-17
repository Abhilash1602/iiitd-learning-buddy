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

    def get_student_context(self, student_id: str) -> str:
        """
        Fetch the student's academic profile, skills, and coursework from Neo4j
        and format it into a compact text block for the LLM.
        """
        if not student_id:
            return "No Student ID provided."

        query = """
        MATCH (s:Student {rollno: $student_id})
        OPTIONAL MATCH (s)-[:HAS_SKILL]->(sk:Skill)
        OPTIONAL MATCH (s)-[t:TOOK]->(c:Course)
        RETURN
            s.cpi AS cpi,
            s.spi AS spi,
            s.tenth_marks AS tenth,
            s.twelfth_marks AS twelfth,
            collect(DISTINCT sk.name) AS skills,
            collect(DISTINCT {
                course_code: c.course_code,
                grade: t.grade,
                semester: t.semester
            }) AS courses
        """

        try:
            with self.driver.session() as session:
                result = session.run(query, student_id=student_id.strip().upper()).data()

            if not result:
                return f"No records found in the Knowledge Graph for Student ID: {student_id}"

            data = result[0]
            context_parts = [f"### Knowledge Graph Profile for {student_id.strip().upper()} ###"]

            if data.get("cpi") is not None:
                context_parts.append(f"- Current CPI: {data['cpi']}")

            if data.get("spi") is not None:
                context_parts.append(f"- Last SPI: {data['spi']}")

            if data.get("tenth") is not None:
                context_parts.append(f"- 10th Marks: {data['tenth']}")

            if data.get("twelfth") is not None:
                context_parts.append(f"- 12th Marks: {data['twelfth']}")

            skills = [skill for skill in data.get("skills", []) if skill]
            if skills:
                context_parts.append(f"- Technical Skills: {', '.join(skills)}")

            courses = [
                course
                for course in data.get("courses", [])
                if course and course.get("course_code")
            ]
            if courses:
                course_list = ", ".join(
                    f"{course['course_code']} ({course.get('grade', 'N/A')})"
                    for course in courses
                )
                context_parts.append(f"- Coursework History: {course_list}")

            return "\n".join(context_parts)

        except Exception as exc:
            print(f"Neo4j Connection Error: {exc}")
            return "Error retrieving data from Knowledge Graph."


neo4j_service = Neo4jAdvisorService()
