import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.main import create_app
from app.services.llm import LLMError


class FakeSearcher:
    def search(self, query, top_k):
        return [{"chunk_id": "p1#0", "title": "Title", "text": f"About {query}"}]


class FakeLLM:
    def stream(self, messages):
        yield "It is ρ "
        yield "[1][7]."

    def complete(self, messages):
        return "full question"


def make_client(tmp_path, make_llm=lambda provider: FakeLLM()):
    return TestClient(create_app(FakeSearcher(), make_llm, page_folder=tmp_path / "missing"))


def ask(client, **body):
    response = client.post("/api/chat", json=body)
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()]


def test_chat_streams_events(tmp_path):
    events = ask(make_client(tmp_path), question="Why?")
    assert [event["type"] for event in events] == ["passages", "text", "text", "done"]
    assert events[-1]["answer"] == "It is ρ [1][7]."
    assert [source["chunk_id"] for source in events[-1]["sources"]] == ["p1#0"]
    assert events[-1]["invalid_citations"] == [7]


def test_history_rewrites_the_question(tmp_path):
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    assert ask(make_client(tmp_path), question="it?", history=history)[0]["search_query"] == "full question"


def test_llm_problems_become_an_error_event(tmp_path):
    def no_key(provider):
        raise LLMError("No API key")
    assert ask(make_client(tmp_path, no_key), question="Why?") == [{"type": "error", "message": "No API key"}]


def test_bad_requests_are_rejected(tmp_path):
    client = make_client(tmp_path)
    for body in ({"question": "  "}, {"question": "a", "provider": "x"},
                 {"question": "a", "history": [{"role": "system", "content": "x"}]}):
        assert client.post("/api/chat", json=body).status_code == 422


def test_providers_never_expose_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    response = make_client(tmp_path).get("/api/providers")
    assert response.json()[0]["ready"] is True and "secret-key" not in response.text


def test_search_returns_passages_without_the_llm(tmp_path):
    def no_llm(provider):
        raise AssertionError("search must not use the LLM")

    response = make_client(tmp_path, no_llm).post("/api/search", json={"query": " noise ", "top_k": 3})
    assert response.status_code == 200
    assert response.json() == [{"chunk_id": "p1#0", "title": "Title", "text": "About noise"}]
    assert make_client(tmp_path).post("/api/search", json={"query": " "}).status_code == 422
