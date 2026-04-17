from app.graph.schemas.academic_planning import (

    AcademicAnalysisModel,
    AnalysisScopeModel,
    InputContextSummaryModel,
)

def academic_analyzer_node(state):
    analysis = AcademicAnalysisModel(
        analysis_scope=AnalysisScopeModel(
            program_profile_used="CSE_AI",
            track_profiles_evaluated=["thesis", "capstone"],
            regulation_scopes_used=["MTECH_CSE_AI", "MTECH_CSE_GEN"],
            student_specific=False,
            term_scope="Monsoon",
            analysis_mode="comparison",
        ),
        input_context_summary=InputContextSummaryModel(
            student_roll_number=state.get("student_roll_number"),
            used_uploaded_transcript=False,
            used_uploaded_resume=False,
            used_neo4j_student_history=False,
            used_neo4j_course_catalog=True,
            used_regulation_chunks=True,
        ),
        academic_summary="Generated academic comparison for Monsoon term under AI specialization.",
        analysis_confidence=0.86,
    )

    return {
        **state,
        "academic_analysis": analysis.model_dump(),
    }