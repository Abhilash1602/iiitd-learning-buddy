"""
FAISS-based Course Retriever for RAG Pipeline
Handles course queries using vector similarity search
"""
import os
import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional
from sentence_transformers import SentenceTransformer
import faiss
import json

class FAISSCourseRetriever:
    def __init__(self, csv_path: str = "data/courses.csv"):
        """Initialize FAISS retriever with course data"""
        self.csv_path = csv_path
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.courses_df = None
        self.index = None
        self.embeddings = None
        
        self._load_and_index_courses()
    
    def _load_and_index_courses(self):
        """Load CSV and create FAISS index"""
        try:
            # Load CSV
            if not os.path.exists(self.csv_path):
                print(f"[WARNING] CSV file not found at {self.csv_path}")
                return
            
            self.courses_df = pd.read_csv(self.csv_path)
            print(f"[OK] Loaded {len(self.courses_df)} courses from CSV")
            
            # Create text representations for embedding
            course_texts = []
            for idx, row in self.courses_df.iterrows():
                # Combine relevant columns for embedding
                text = f"{row['Course Name']} {row['Course Code']} {row['Course Acronym']} {row['Semester']} {row['Requirement Type']}"
                course_texts.append(text)
            
            # Generate embeddings
            print("[INFO] Generating embeddings...")
            self.embeddings = self.model.encode(course_texts, convert_to_numpy=True)
            
            # Create FAISS index
            dimension = self.embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dimension)
            self.index.add(self.embeddings.astype(np.float32))
            print(f"[OK] FAISS index created with {len(self.embeddings)} embeddings")
            
        except Exception as e:
            print(f"[ERROR] Error loading courses: {e}")
    
    def retrieve_courses(self, query: str, top_k: int = 5, filters: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
        """
        Retrieve courses based on query and optional filters
        
        Args:
            query: User query (e.g., "AI courses in monsoon")
            top_k: Number of results to return
            filters: Optional dict with keys like 'semester', 'specialization', 'requirement_type'
        
        Returns:
            List of course dictionaries
        """
        if self.index is None or self.courses_df is None:
            return []
        
        try:
            # Encode query
            query_embedding = self.model.encode([query], convert_to_numpy=True)
            
            # Search in FAISS - get more results for better filtering
            distances, indices = self.index.search(query_embedding.astype(np.float32), min(top_k * 8, len(self.courses_df)))
            
            results = []
            for idx in indices[0]:
                if idx < len(self.courses_df):
                    course = self.courses_df.iloc[idx].to_dict()
                    
                    # Apply semester filter if provided
                    if filters and filters.get('semester'):
                        course_semester = str(course.get('Semester', '')).lower().strip()
                        filter_semester = filters['semester'].lower().strip()
                        # Check if semester matches (handles "Monsoon", "Winter", "Monsoon/Winter")
                        if filter_semester not in course_semester:
                            continue
                    
                    # Apply requirement type filter if provided
                    if filters and filters.get('requirement_type'):
                        if filters['requirement_type'].lower() not in str(course.get('Requirement Type', '')).lower():
                            continue
                    
                    results.append(course)
                    
                    # Stop if we have enough results
                    if len(results) >= top_k:
                        break
            
            return results
            
        except Exception as e:
            print(f"[ERROR] Retrieval error: {e}")
            return []
    
    def get_courses_by_semester(self, semester: str) -> List[Dict[str, Any]]:
        """Get all courses offered in a specific semester"""
        if self.courses_df is None:
            return []
        
        semester_lower = semester.lower()
        matching = self.courses_df[
            self.courses_df['Semester'].str.lower().str.contains(semester_lower, na=False)
        ]
        return matching.to_dict('records')
    
    def get_courses_by_specialization(self, specialization: str = "AI") -> List[Dict[str, Any]]:
        """Get all core/mandatory courses for a specialization"""
        if self.courses_df is None:
            return []
        
        # Filter by requirement type containing the specialization
        matching = self.courses_df[
            self.courses_df['Requirement Type'].str.contains(specialization, case=False, na=False) |
            self.courses_df['Course Acronym'].str.contains(specialization, case=False, na=False)
        ]
        return matching.to_dict('records')
    
    def search_courses(self, query: str, semester: Optional[str] = None) -> Dict[str, Any]:
        """
        Comprehensive course search
        
        Args:
            query: Search query
            semester: Optional semester filter
        
        Returns:
            Structured response with courses
        """
        # Apply filters
        filters = {}
        if semester:
            filters['semester'] = semester
        
        results = self.retrieve_courses(query, top_k=20, filters=filters)
        
        # Format response
        return {
            "query": query,
            "semester_filter": semester,
            "total_results": len(results),
            "courses": [
                {
                    "name": course.get('Course Name'),
                    "code": course.get('Course Code'),
                    "acronym": course.get('Course Acronym'),
                    "semester": course.get('Semester'),
                    "requirement_type": course.get('Requirement Type'),
                    "offered_by": course.get('Offered By'),
                }
                for course in results
            ]
        }


# Initialize global retriever
try:
    faiss_course_retriever = FAISSCourseRetriever("data/courses.csv")
    print("[OK] FAISS Course Retriever initialized")
except Exception as e:
    print(f"[ERROR] Failed to initialize FAISS: {e}")
    faiss_course_retriever = None
