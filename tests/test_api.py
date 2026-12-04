"""API tests with the advisor graph replaced by a fake (no LLM, Neo4j or Chroma)."""

import json

import pytest
from fastapi.testclient import TestClient

import app.routes.chat as chat
from app.routes.main import app


class FakeGraph:
    final = {
        "final_answer": "Take CSE543 next semester.",
        "query_context": {"intent": "academic_query", "program_scope": "CSE_GEN"},
        "verification": {"passed": True, "attempts": 1, "feedback": ""},
        "retrieved_regulation_chunks": [
            {"text": "Students must earn 48 credits.", "metadata": {"document_label": "M.Tech CSE Regulations",
                                                                     "section_heading": "Credits"}},
        ],
    }

    async def ainvoke(self, state):
        return {**state, **self.final}

    async def astream(self, state, stream_mode=None):
        for node in ("query_planner", "analysis_fanout", "run_advisor_tools", "final_advisor_synthesizer"):
            yield "updates", {node: {}}
        yield "values", {**state, **self.final}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(chat, "advisor_graph", FakeGraph())
    return TestClient(app)


def _events(body: str):
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_meta_and_courses(client):
    scopes = {s["scope"] for s in client.get("/meta").json()["specializations"]}
    assert {"CSE_GEN", "CSE_AI"} <= scopes
    results = client.get("/courses", params={"q": "machine learning", "limit": 100}).json()["results"]
    assert any("CSE543" in r["all_codes"] for r in results)
    assert client.get("/courses/cse 543").json()["course_name"] == "Machine Learning"
    assert client.get("/courses/XYZ999").status_code == 404


def test_query_returns_facts_and_citations(client):
    body = client.post("/chat/query", data={"message": "What next?", "session_id": "api-q"}).json()
    assert body["answer"].startswith("Take CSE543")
    assert body["program_scope"] == "CSE_GEN"
    assert body["citations"][0]["source"] == "M.Tech CSE Regulations"
    assert "feedback" not in body["verification"]


def test_stream_emits_progress_then_answer_and_persists(client):
    with client.stream("POST", "/chat/stream", data={"message": "Plan?", "session_id": "api-s"},
                       files={"resume_file": ("cv.txt", b"python pytorch", "text/plain")}) as response:
        body = "".join(response.iter_text())
    events = _events(body)
    names = [e for e, _ in events]
    assert names[-2:] == ["answer", "done"]
    progress = [d["node"] for e, d in events if e == "progress"]
    assert progress == ["query_planner", "run_advisor_tools", "final_advisor_synthesizer"]
    assert events[-2][1]["answer"].startswith("Take CSE543")

    turns = client.get("/chat/session/api-s/history").json()["turns"]
    assert len(turns) == 1 and turns[0]["metadata"]["resume_uploaded"] is True

    deleted = client.delete("/chat/session/api-s").json()
    assert any(deleted["deleted"].values())
    assert client.delete("/chat/session/api-s").status_code == 404


def test_stream_reports_errors(client, monkeypatch):
    class Broken(FakeGraph):
        async def astream(self, state, stream_mode=None):
            raise RuntimeError("model offline")
            yield  # pragma: no cover

    monkeypatch.setattr(chat, "advisor_graph", Broken())
    with client.stream("POST", "/chat/stream", data={"message": "x", "session_id": "api-e"}) as response:
        events = _events("".join(response.iter_text()))
    assert events[0][0] == "error" and "model offline" in events[0][1]["message"]
