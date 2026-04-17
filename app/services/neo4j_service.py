from neo4j import GraphDatabase
from typing import Dict, Any

class Neo4jAdvisorService:
    def __init__(self, uri="bolt://localhost:7687"):
        # We use auth=None because that is how we set up the local development DB
        self.driver = GraphDatabase.driver(uri, auth=None)

    def close(self):
        self.driver.close()

    def get_student_context(self, student_id: str) -> str:
        """
        Fetches the student's academic profile, skills, and coursework from Neo4j
        and formats it into a text block for the LLM context window.
        """
        if not student_id:
            return "No Student ID provided."

        query = """
        MATCH (s:Student {rollno: $student_id})
        OPTIONAL MATCH (s)-[:HAS_SKILL]->(sk:Skill)
        OPTIONAL MATCH (s)-[t:TOOK]->(c:Course)
        RETURN s.cpi AS cpi, s.spi AS spi, 
               s.tenth_marks AS tenth, s.twelfth_marks AS twelfth,
               collect(DISTINCT sk.name) AS skills,
               collect(DISTINCT {course_code: c.course_code, grade: t.grade}) AS courses
        """
        
        try:
            with self.driver.session() as session:
                result = session.run(query, student_id=student_id).data()

            if not result:
                return f"No records found in the Knowledge Graph for Student ID: {student_id}"

            data = result[0]
            
            # Format the data into a readable string for the LLM Prompt
            context_parts = [f"### Knowledge Graph Profile for {student_id} ###"]
            
            if data.get('cpi') is not None:
                context_parts.append(f"- Current CPI: {data['cpi']}")
            if data.get('spi') is not None:
                context_parts.append(f"- Last SPI: {data['spi']}")
            
            skills = data.get('skills', [])
            if skills:
                # Filter out empty strings just in case
                valid_skills = [sk for sk in skills if sk]
                if valid_skills:
                    context_parts.append(f"- Technical Skills: {', '.join(valid_skills)}")
                
            courses = data.get('courses', [])
            if courses:
                course_list = ", ".join([f"{c['course_code']} ({c['grade']})" for c in courses if c.get('course_code')])
                if course_list:
                    context_parts.append(f"- Coursework History: {course_list}")

            return "\n".join(context_parts)
            
        except Exception as e:
            print(f"Neo4j Connection Error: {e}")
            return "Error retrieving data from Knowledge Graph."

# Instantiate a singleton for the app to use
neo4j_service = Neo4jAdvisorService()