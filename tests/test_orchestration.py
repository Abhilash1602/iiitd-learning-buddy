"""Orchestration tests: tool node, verifier loop and parallel analyzer fan-out.

Every LLM-backed node is replaced with a stub, so these run without Ollama or Neo4j.
"""

import app.graph.builder as builder
from app.graph.nodes.tool_nodes import (
    MAX_SYNTHESIS_ATTEMPTS,
    resolve_program_scope,
    run_advisor_tools_node,
    should_retry_synthesis,
    verify_answer_node,
)


def test_resolve_program_scope_priority():
    assert resolve_program_scope({"specialization": "CSE_GEN"}) == "CSE_GEN"
    assert resolve_program_scope({"specialization": "AI Specialization"}) == "CSE_AI"
    # "explain" must not be read as "ai"
    assert resolve_program_scope({"specialization": "please explain",
                                  "query_context": {"program_scope": "CSE_GEN"}}) == "CSE_GEN"
    assert resolve_program_scope({"transcript_meta": {"program_scope": "CSE_AI"}}) == "CSE_AI"


def test_run_advisor_tools_node_academic_query():
    state = {
        "message": "Which electives should I take next semester? Am I eligible for CSE546?",
        "specialization": "CSE_AI",
        "query_context": {"requires_academic_analysis": True},
        "user_context": {"transcript_structured": [
            {"course_code": "CSE543", "course_name": "Machine Learning", "credits": 4, "grade": "A"},
        ]},
    }
    update = run_advisor_tools_node(state)
    results = update["tool_results"]
    assert update["query_context"]["program_scope"] == "CSE_AI"
    assert "degree_audit" in results and "course_recommendations" in results
    assert "error" not in results
    assert update["institutional_context"]["advisor_tools"] is results
    assert any(c["course_code"] == "CSE546" for c in results.get("eligibility_checks", []))


def test_verify_answer_flags_invented_codes_then_gives_up_with_caution():
    state = {"final_answer": "Take CSE999 and CSE543 next.", "user_context": {}}
    first = verify_answer_node(state)
    assert first["verification"]["unknown_course_codes"] == ["CSE999"]
    assert should_retry_synthesis({**state, **first}) == "final_advisor_synthesizer"

    state = {**state, **first}
    for _ in range(MAX_SYNTHESIS_ATTEMPTS - 1):
        state = {**state, **verify_answer_node(state)}
    assert should_retry_synthesis(state) == "end"
    assert "could not verify CSE999" in state["final_answer"]


def test_verify_answer_passes_clean_answer():
    update = verify_answer_node({"final_answer": "Take CSE543 next.", "user_context": {}})
    assert update["verification"]["passed"]
    assert should_retry_synthesis(update) == "end"


def test_select_analyzers():
    assert builder.select_analyzers({"query_context": {}}) == ["analysis_join"]
    both = {"query_context": {"requires_academic_analysis": True, "requires_career_analysis": True}}
    assert builder.select_analyzers(both) == ["academic_analyzer", "profile_career_analyzer"]


def test_graph_runs_analyzers_in_parallel_and_merges(monkeypatch):
    calls = []

    def stub(name, update):
        def node(state):
            calls.append(name)
            return update(state) if callable(update) else update
        return node

    plan = {"intent": "career_query", "requires_academic_analysis": True,
            "requires_career_analysis": True, "requires_pathway_generation": False}
    stubs = {
        "ingest_user_request_node": {},
        "load_session_memory_node": {},
        "summarize_session_memory_node": {},
        "process_optional_uploads_node": {},
        "store_or_update_uploaded_data_node": {},
        "query_planner_node": {"query_context": plan},
        "load_relevant_context_based_on_intent_node": {},
        "normalize_and_prepare_context_node": {},
        "retrieve_regulation_context_node": {},
        # Legacy nodes return the whole state; delta_only must strip unchanged keys.
        "academic_analyzer_node": lambda s: {**s, "academic_analysis": {"ok": 1}, "reasoning": {"academic": 1}},
        "profile_career_analyzer_node": lambda s: {**s, "profile_career_analysis": {"ok": 1},
                                                   "reasoning": {"career": 1}},
        "pathway_planner_node": {},
        "final_advisor_synthesizer_node": {"final_answer": "Consider CSE543."},
    }
    for name, update in stubs.items():
        monkeypatch.setattr(builder, name, stub(name, update))

    final = builder.build_graph().invoke({"message": "Which companies fit me?", "session_id": "t"})

    assert final["academic_analysis"] == {"ok": 1}
    assert final["profile_career_analysis"] == {"ok": 1}
    assert final["reasoning"] == {"academic": 1, "career": 1}
    assert final["verification"]["passed"]
    assert "tool_results" in final
    assert calls.count("final_advisor_synthesizer_node") == 1
    assert "pathway_planner_node" not in calls


def test_track_named_in_question_overrides_selection():
    from app.graph.nodes.query_planner import _infer_program_scope_from_state_or_query

    state = {"specialization": "CSE_GEN", "message": "What are the AI specialization requirements?"}
    assert resolve_program_scope(state) == "CSE_AI"
    assert resolve_program_scope({"specialization": "CSE_AI", "message": "what next?"}) == "CSE_AI"
    # UI sends scope codes; "cse_ai" must not be treated as General
    assert _infer_program_scope_from_state_or_query("UNKNOWN", "CSE_AI", "what next?", False) == "CSE_AI"
    assert _infer_program_scope_from_state_or_query("UNKNOWN", "CSE_GEN", "what next?", False) == "CSE_GEN"


def test_verifier_ignores_codes_the_student_asked_about():
    state = {"message": "Is CSE999 a real course?", "final_answer": "CSE999 does not exist.", "user_context": {}}
    assert verify_answer_node(state)["verification"]["passed"]
