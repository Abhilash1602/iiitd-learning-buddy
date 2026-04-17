from typing import TypedDict, NotRequired, List, Dict, Any


class QueryContextDict(TypedDict, total=False):
    user_query: str
    normalized_query: str
    intent: str
    sub_intents: List[str]
    query_mode: str
    program_scope: str
    program_scope_candidates: List[str]
    track_option: str
    track_option_candidates: List[str]
    requested_term: str
    requested_semester_number: int | None
    comparison_mode: str
    student_specificity: str
    has_student_roll_number: bool
    has_resume_context: bool
    has_transcript_context: bool
    has_regulation_context: bool
    requires_regulation_retrieval: bool
    requires_academic_analysis: bool
    requires_career_analysis: bool
    requires_pathway_generation: bool
    needs_course_catalog: bool
    needs_bucket_reasoning: bool
    needs_student_history: bool
    needs_ta_policy_reasoning: bool
    needs_internship_policy_reasoning: bool
    needs_research_funding_reasoning: bool
    regulation_scopes: List[str]
    academic_tasks: List[str]
    available_context: Dict[str, Any]
    course_filters: Dict[str, Any]
    neo4j_retrieval_plan: Dict[str, Any]
    missing_information: List[str]
    planner_confidence: float
    planner_notes: str


class AcademicAnalysisDict(TypedDict, total=False):
    analysis_scope: Dict[str, Any]
    input_context_summary: Dict[str, Any]
    student_academic_snapshot: Dict[str, Any]
    requirement_snapshot: Dict[str, Any]
    eligibility_checks: Dict[str, Any]
    candidate_courses_raw: List[Dict[str, Any]]
    candidate_courses_by_bucket: Dict[str, List[Dict[str, Any]]]
    recommended_plans: List[Dict[str, Any]]
    track_comparison: Dict[str, Any]
    policy_constraints: Dict[str, Any]
    warnings: List[str]
    assumptions: List[str]
    missing_data_effects: List[str]
    supporting_evidence: Dict[str, Any]
    academic_summary: str
    analysis_confidence: float