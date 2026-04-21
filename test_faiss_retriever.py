"""
Test FAISS Course Retriever
"""
from app.services.faiss_course_retriever import faiss_course_retriever

def test_faiss_retriever():
    print("=" * 70)
    print("Testing FAISS Course Retriever")
    print("=" * 70)
    
    if not faiss_course_retriever:
        print("✗ Retriever not initialized!")
        return
    
    # Test 1: Search query
    print("\n1. Testing semantic search: 'AI courses in monsoon'")
    print("-" * 70)
    result = faiss_course_retriever.search_courses("AI courses in monsoon", semester="Monsoon")
    print(f"Found {result['total_results']} courses:")
    for course in result['courses']:
        print(f"  • {course['name']} ({course['code']}) - {course['semester']}")
    
    # Test 2: Get courses by semester
    print("\n2. Testing semester filter: Monsoon semester courses")
    print("-" * 70)
    monsoon_courses = faiss_course_retriever.get_courses_by_semester("Monsoon")
    print(f"Found {len(monsoon_courses)} courses in Monsoon:")
    for course in monsoon_courses[:5]:
        print(f"  • {course['Course Name']} ({course['Course Code']})")
    
    # Test 3: Get AI specialization courses
    print("\n3. Testing specialization filter: AI courses")
    print("-" * 70)
    ai_courses = faiss_course_retriever.get_courses_by_specialization("AI")
    print(f"Found {len(ai_courses)} AI-related courses:")
    for course in ai_courses[:5]:
        print(f"  • {course['Course Name']} ({course['Course Code']}) - {course['Requirement Type']}")
    
    # Test 4: Machine Learning courses
    print("\n4. Testing query: 'machine learning courses'")
    print("-" * 70)
    result = faiss_course_retriever.search_courses("machine learning courses")
    print(f"Found {result['total_results']} courses:")
    for course in result['courses']:
        print(f"  • {course['name']} ({course['code']}) - {course['requirement_type']}")
    
    # Test 5: Winter semester deep learning
    print("\n5. Testing combined query: 'deep learning in winter'")
    print("-" * 70)
    result = faiss_course_retriever.search_courses("deep learning", semester="Winter")
    print(f"Found {result['total_results']} courses:")
    for course in result['courses']:
        print(f"  • {course['name']} ({course['code']}) - {course['semester']}")
    
    print("\n" + "=" * 70)
    print("✓ All tests completed!")
    print("=" * 70)

if __name__ == "__main__":
    test_faiss_retriever()
