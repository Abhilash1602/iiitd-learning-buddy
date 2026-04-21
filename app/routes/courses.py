"""
Course Query Endpoint - handles semantic course searches
"""
from fastapi import APIRouter, Query
from typing import Optional
from app.services.faiss_course_retriever import faiss_course_retriever

router = APIRouter()


@router.get("/courses/search")
async def search_courses(
    query: str = Query(..., description="Course search query"),
    semester: Optional[str] = Query(None, description="Filter by semester (Monsoon/Winter)"),
    top_k: int = Query(5, description="Number of results")
):
    """
    Search for courses using semantic similarity
    
    Examples:
    - /courses/search?query=AI courses in monsoon
    - /courses/search?query=machine learning&semester=Winter
    - /courses/search?query=deep learning electives
    """
    if not faiss_course_retriever:
        return {"error": "Course retriever not initialized"}
    
    results = faiss_course_retriever.search_courses(query, semester=semester)
    return results


@router.get("/courses/semester")
async def get_courses_by_semester(
    semester: str = Query(..., description="Semester name (Monsoon or Winter)")
):
    """
    Get all courses offered in a specific semester
    
    Examples:
    - /courses/semester?semester=Monsoon
    - /courses/semester?semester=Winter
    """
    if not faiss_course_retriever:
        return {"error": "Course retriever not initialized"}
    
    courses = faiss_course_retriever.get_courses_by_semester(semester)
    return {
        "semester": semester,
        "total_courses": len(courses),
        "courses": [
            {
                "name": c.get('Course Name'),
                "code": c.get('Course Code'),
                "acronym": c.get('Course Acronym'),
                "requirement_type": c.get('Requirement Type'),
                "offered_by": c.get('Offered By'),
            }
            for c in courses
        ]
    }


@router.get("/courses/specialization")
async def get_courses_by_specialization(
    specialization: str = Query("AI", description="Specialization name")
):
    """
    Get all core/mandatory courses for a specialization
    
    Examples:
    - /courses/specialization?specialization=AI
    - /courses/specialization?specialization=Machine Learning
    """
    if not faiss_course_retriever:
        return {"error": "Course retriever not initialized"}
    
    courses = faiss_course_retriever.get_courses_by_specialization(specialization)
    return {
        "specialization": specialization,
        "total_courses": len(courses),
        "courses": [
            {
                "name": c.get('Course Name'),
                "code": c.get('Course Code'),
                "acronym": c.get('Course Acronym'),
                "semester": c.get('Semester'),
                "requirement_type": c.get('Requirement Type'),
                "offered_by": c.get('Offered By'),
            }
            for c in courses
        ]
    }
