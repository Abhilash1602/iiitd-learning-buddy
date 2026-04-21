from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# =========================================================
# Shared literals / enums
# =========================================================

IntentType = Literal[
    "academic_query",
    "career_query",
    "pathway_query",
    "regulation_query",
    "mixed_query",
    "general_query",
]

QueryMode = Literal[
    "general_planning",
    "student_specific_planning",
    "eligibility_check",
    "regulation_lookup",
    "comparison",
    "pathway_selection",
]

ProgramScope = Literal[
    "CSE_AI",
    "CSE_GEN",
    "MTECH_RESEARCH_CSE",
    "UNKNOWN",
]

TrackOption = Literal[
    "thesis",
    "capstone",
    "scholarly_paper",
    "coursework_only",
    "internship_credit",
    "internship_non_credit",
    "collaborative_thesis",
    "unknown",
]

TermType = Literal["monsoon", "winter", "summer", "unknown"]

ComparisonMode = Literal[
    "none",
    "thesis_vs_capstone",
    "gen_vs_ai",
    "other",
]

StudentSpecificity = Literal[
    "no_identity",
    "rollno_only",
    "uploaded_docs_only",
    "rollno_and_docs",
]

DifficultyLevel = Literal["low", "medium", "high", "unknown"]

RegulationScope = Literal[
    "MTECH_CSE_AI",
    "MTECH_CSE_GEN",
    "INTERNSHIP_GUIDELINES_CSE_2024",
    "TA_POLICY_PG",
    "MTECH_RESEARCH_TRAVEL_ASSISTANCE",
]

AcademicTask = Literal[
    "recommend_courses",
    "check_bucket_completion",
    "compare_thesis_capstone",
    "check_internship_eligibility",
    "check_ta_constraints",
    "check_general_graduation_constraints",
    "explain_program_rules",
    "estimate_next_term_load",
    "analyze_course_outcomes",
]

ProgramBucket = Literal[
    "ai_core",
    "ai_core_elective",
    "ai_regular_elective",
    "cse_core_algorithms",
    "cse_core_ml",
    "cse_core_systems",
    "open_elective",
    "unknown",
]

EligibilityStatus = Literal[
    "feasible",
    "conditionally_feasible",
    "not_applicable",
    "blocked",
]

AnalysisMode = Literal[
    "planning",
    "eligibility",
    "comparison",
    "rule_explanation",
]

DataCompleteness = Literal["none", "partial", "sufficient"]

PressureLevel = Literal["low", "medium", "high"]

ProgramProfileUsed = Literal[
    "CSE_AI",
    "CSE_GEN",
    "MTECH_RESEARCH_CSE",
]


# =========================================================
# Query Planner output models
# =========================================================

class AvailableContextModel(BaseModel):
    resume_uploaded: bool = False
    transcript_uploaded: bool = False
    regulation_uploaded: bool = False
    recent_chat_history_loaded: bool = False
    session_summary_loaded: bool = False


class CourseFiltersModel(BaseModel):
    term: Optional[str] = None
    program_bucket: Optional[ProgramBucket] = None
    credit_preference: Optional[int] = None
    max_difficulty: Optional[DifficultyLevel] = None
    include_prerequisite_check: bool = True
    prefer_professors: List[str] = Field(default_factory=list)
    exclude_completed_courses: bool = False


class Neo4jRetrievalPlanModel(BaseModel):
    fetch_student_subgraph: bool = False
    fetch_term_courses: bool = False
    fetch_course_difficulty: bool = False
    fetch_professor_links: bool = False
    fetch_project_course_links: bool = False
    fetch_completed_courses: bool = False
    fetch_ta_history: bool = False


class QueryContextModel(BaseModel):
    user_query: str
    normalized_query: str = ""
    intent: IntentType = "general_query"
    sub_intents: List[str] = Field(default_factory=list)

    query_mode: QueryMode = "general_planning"

    program_scope: ProgramScope = "UNKNOWN"
    program_scope_candidates: List[ProgramScope] = Field(default_factory=list)

    track_option: TrackOption = "unknown"
    track_option_candidates: List[TrackOption] = Field(default_factory=list)

    requested_term: TermType = "unknown"
    requested_semester_number: Optional[int] = None
    comparison_mode: ComparisonMode = "none"

    student_specificity: StudentSpecificity = "no_identity"
    has_student_roll_number: bool = False
    has_resume_context: bool = False
    has_transcript_context: bool = False
    has_regulation_context: bool = False

    requires_regulation_retrieval: bool = False
    requires_academic_analysis: bool = False
    requires_career_analysis: bool = False
    requires_pathway_generation: bool = False
    use_faiss_course_retrieval: bool = False

    needs_course_catalog: bool = False
    needs_bucket_reasoning: bool = False
    needs_student_history: bool = False
    needs_ta_policy_reasoning: bool = False
    needs_internship_policy_reasoning: bool = False
    needs_research_funding_reasoning: bool = False

    regulation_scopes: List[RegulationScope] = Field(default_factory=list)
    academic_tasks: List[AcademicTask] = Field(default_factory=list)

    available_context: AvailableContextModel = Field(
        default_factory=AvailableContextModel
    )
    course_filters: CourseFiltersModel = Field(default_factory=CourseFiltersModel)
    neo4j_retrieval_plan: Neo4jRetrievalPlanModel = Field(
        default_factory=Neo4jRetrievalPlanModel
    )

    missing_information: List[str] = Field(default_factory=list)
    planner_confidence: float = 0.0
    planner_notes: str = ""


# =========================================================
# Academic Analyzer output models
# =========================================================

class KnownCompletedCourseModel(BaseModel):
    course_code: str
    course_name: Optional[str] = None
    credits: Optional[int] = None
    grade: Optional[str] = None
    semester: Optional[str] = None


class KnownSPIMetricModel(BaseModel):
    semester: str
    spi: Optional[float] = None


class KnownTARecordModel(BaseModel):
    semester: Optional[str] = None
    course_code: Optional[str] = None
    ta_grade: Optional[str] = None
    notes: Optional[str] = None


class StudentAcademicSnapshotModel(BaseModel):
    known_completed_courses: List[KnownCompletedCourseModel] = Field(default_factory=list)
    known_completed_credits: Optional[int] = None
    known_cgpa: Optional[float] = None
    known_spi: List[KnownSPIMetricModel] = Field(default_factory=list)
    known_ta_record: List[KnownTARecordModel] = Field(default_factory=list)
    known_bucket_progress: Dict[str, str] = Field(default_factory=dict)
    data_completeness: DataCompleteness = "none"


class BucketRequirementModel(BaseModel):
    bucket_name: str
    minimum_credits: Optional[int] = None
    minimum_course_count: Optional[int] = None
    allowed_course_types: List[str] = Field(default_factory=list)
    notes: str = ""


class RequirementSnapshotModel(BaseModel):
    program_total_credits: Optional[int] = None
    track_total_coursework_credits: Optional[int] = None
    track_project_or_thesis_credits: Optional[int] = None
    summer_refresher_required: Optional[bool] = None
    bucket_requirements: List[BucketRequirementModel] = Field(default_factory=list)
    crosswalk_rules: List[str] = Field(default_factory=list)
    hard_constraints: List[str] = Field(default_factory=list)


class PathEligibilityModel(BaseModel):
    status: EligibilityStatus = "not_applicable"
    reasons: List[str] = Field(default_factory=list)


class EligibilityChecksModel(BaseModel):
    thesis_path: PathEligibilityModel = Field(default_factory=PathEligibilityModel)
    capstone_path: PathEligibilityModel = Field(default_factory=PathEligibilityModel)
    scholarly_paper_path: PathEligibilityModel = Field(default_factory=PathEligibilityModel)
    internship_credit_option: PathEligibilityModel = Field(default_factory=PathEligibilityModel)
    internship_non_credit_option: PathEligibilityModel = Field(default_factory=PathEligibilityModel)
    collaborative_thesis_option: PathEligibilityModel = Field(default_factory=PathEligibilityModel)


class CourseObjectModel(BaseModel):
    course_code: str
    course_name: str
    credits: Optional[int] = None
    term: Optional[str] = None
    professors: List[str] = Field(default_factory=list)
    prerequisites_text: Optional[str] = None
    preferable_prerequisites_text: Optional[str] = None
    average_grade: Optional[float] = None
    grade_distribution: Optional[str] = None
    difficulty_signal: Optional[DifficultyLevel] = None
    bucket_tags: List[str] = Field(default_factory=list)
    selection_reason: Optional[str] = None


class CandidateCoursesByBucketModel(BaseModel):
    ai_core: List[CourseObjectModel] = Field(default_factory=list)
    ai_core_elective: List[CourseObjectModel] = Field(default_factory=list)
    ai_regular_elective: List[CourseObjectModel] = Field(default_factory=list)
    cse_core_algorithms: List[CourseObjectModel] = Field(default_factory=list)
    cse_core_ml: List[CourseObjectModel] = Field(default_factory=list)
    cse_core_systems: List[CourseObjectModel] = Field(default_factory=list)
    open_elective: List[CourseObjectModel] = Field(default_factory=list)
    uncategorized: List[CourseObjectModel] = Field(default_factory=list)


class RecommendedPlanModel(BaseModel):
    plan_id: str
    plan_name: str
    target_track: str
    term: str
    recommended_courses: List[CourseObjectModel] = Field(default_factory=list)
    total_credits: int = 0
    bucket_coverage: List[str] = Field(default_factory=list)
    pros: List[str] = Field(default_factory=list)
    risks: List[str] = Field(default_factory=list)
    why_this_plan: str = ""


class TrackAssessmentModel(BaseModel):
    recommended_monsoon_focus: List[str] = Field(default_factory=list)
    bucket_pressure: Optional[PressureLevel] = None
    schedule_pressure: Optional[PressureLevel] = None
    comments: List[str] = Field(default_factory=list)


class TrackComparisonModel(BaseModel):
    thesis: TrackAssessmentModel = Field(default_factory=TrackAssessmentModel)
    capstone: TrackAssessmentModel = Field(default_factory=TrackAssessmentModel)
    best_fit_for_current_query: Optional[str] = None


class PolicyConstraintsModel(BaseModel):
    internship_rules: List[str] = Field(default_factory=list)
    ta_rules: List[str] = Field(default_factory=list)
    assistantship_rules: List[str] = Field(default_factory=list)
    research_funding_rules: List[str] = Field(default_factory=list)


class RegulationEvidenceModel(BaseModel):
    chunk_id: Optional[int] = None
    source: str
    short_rule: str
    short_excerpt: str


class Neo4jEntitiesUsedModel(BaseModel):
    courses: List[str] = Field(default_factory=list)
    professors: List[str] = Field(default_factory=list)
    projects: List[str] = Field(default_factory=list)
    student_nodes: List[str] = Field(default_factory=list)


class SupportingEvidenceModel(BaseModel):
    neo4j_entities_used: Neo4jEntitiesUsedModel = Field(
        default_factory=Neo4jEntitiesUsedModel
    )
    regulation_evidence: List[RegulationEvidenceModel] = Field(default_factory=list)


class InputContextSummaryModel(BaseModel):
    student_roll_number: Optional[str] = None
    used_uploaded_transcript: bool = False
    used_uploaded_resume: bool = False
    used_neo4j_student_history: bool = False
    used_neo4j_course_catalog: bool = False
    used_regulation_chunks: bool = False


class AnalysisScopeModel(BaseModel):
    program_profile_used: ProgramProfileUsed = "CSE_AI"
    track_profiles_evaluated: List[str] = Field(default_factory=list)
    regulation_scopes_used: List[RegulationScope] = Field(default_factory=list)
    student_specific: bool = False
    term_scope: Optional[str] = None
    analysis_mode: AnalysisMode = "planning"


class AcademicAnalysisModel(BaseModel):
    analysis_scope: AnalysisScopeModel
    input_context_summary: InputContextSummaryModel

    student_academic_snapshot: StudentAcademicSnapshotModel = Field(
        default_factory=StudentAcademicSnapshotModel
    )
    requirement_snapshot: RequirementSnapshotModel = Field(
        default_factory=RequirementSnapshotModel
    )
    eligibility_checks: EligibilityChecksModel = Field(
        default_factory=EligibilityChecksModel
    )

    candidate_courses_raw: List[CourseObjectModel] = Field(default_factory=list)
    candidate_courses_by_bucket: CandidateCoursesByBucketModel = Field(
        default_factory=CandidateCoursesByBucketModel
    )
    recommended_plans: List[RecommendedPlanModel] = Field(default_factory=list)

    track_comparison: TrackComparisonModel = Field(default_factory=TrackComparisonModel)
    policy_constraints: PolicyConstraintsModel = Field(default_factory=PolicyConstraintsModel)

    warnings: List[str] = Field(default_factory=list)
    assumptions: List[str] = Field(default_factory=list)
    missing_data_effects: List[str] = Field(default_factory=list)

    supporting_evidence: SupportingEvidenceModel = Field(
        default_factory=SupportingEvidenceModel
    )

    academic_summary: str = ""
    analysis_confidence: float = 0.0
