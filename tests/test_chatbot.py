from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import threading
import time

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.config import read_api_key
from app.services.chatbot import INTRO, NOT_FOUND, Chatbot, cited_numbers
from app.services import llm
from app.services.llm import LLMError, OnlineLLM

HITS = [{"chunk_id": f"paper{n}#0", "title": f"Title {n}", "text": f"Text {n}"} for n in (1, 2, 3)]


class FakeSearcher:
    def __init__(self, hits=HITS):
        self.hits = hits
        self.queries = []

    def search(self, query, top_k):
        self.queries.append(query)
        return self.hits[:top_k]


class FakeLLM:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def stream(self, messages):
        self.calls.append(messages)
        yield self.answers.pop(0)

    def complete(self, messages):
        return "".join(self.stream(messages))


def test_cited_numbers():
    assert cited_numbers("a [2]. b [1, 2][3].") == [2, 1, 3]
    assert cited_numbers("state [A] and [x1]") == []


def test_answer_with_sources():
    llm = FakeLLM("Noise destroys it [2].")
    shown = []
    result = Chatbot(FakeSearcher(), llm).ask("Why?", on_text=shown.append)
    assert "".join(shown) == result["answer"] == "Noise destroys it [2]."
    assert [(s["number"], s["chunk_id"]) for s in result["sources"]] == [(2, "paper2#0")]
    prompt = llm.calls[0][-1]["content"]
    assert "[2] Title 2\nText 2" in prompt and "Question: Why?" in prompt


def test_made_up_citations_are_reported():
    result = Chatbot(FakeSearcher(), FakeLLM("True [1][9][0].")).ask("Why?")
    assert [s["number"] for s in result["sources"]] == [1]
    assert result["invalid_citations"] == [9, 0]


def test_no_passages_does_not_ask_the_llm():
    llm = FakeLLM()
    result = Chatbot(FakeSearcher([]), llm).ask("Why?")
    assert result["answer"] == NOT_FOUND and llm.calls == []
    assert result["needs_sources"] is False


def test_greeting_needs_no_sources():
    assert Chatbot(FakeSearcher(), FakeLLM(INTRO)).ask("hello who are you")["needs_sources"] is False
    assert Chatbot(FakeSearcher(), FakeLLM("Noise [1].")).ask("Why?")["needs_sources"] is True


def test_follow_up_question_is_rewritten_for_search():
    searcher = FakeSearcher()
    llm = FakeLLM("Decoherence is loss [1].", "How is decoherence measured?", "With T2 [1].")
    chatbot = Chatbot(searcher, llm)
    chatbot.ask("What is decoherence?")
    chatbot.ask("How is it measured?")
    assert searcher.queries == ["What is decoherence?", "How is decoherence measured?"]
    old_answer = llm.calls[-1][2]
    assert old_answer["role"] == "assistant" and "[1]" not in old_answer["content"]


def serve(status, body, requests=None, delay=0):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            if requests is not None:
                requests.append((self.path, self.headers["Authorization"], json.loads(data)))
            time.sleep(delay)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.handle_request, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}"


def make_llm(url, **options):
    return OnlineLLM("gemini", api_key="secret", url=url, **options)


def event(text):
    return "data: " + json.dumps({"choices": [{"delta": {"content": text}}]}) + "\n\n"


def test_stream():
    requests = []
    last = 'data: {"choices": [{"delta": {}}]}\n\ndata: {"choices": []}\n\ndata: [DONE]\n\n'
    url = serve(200, event("Hel") + event("lo ρ") + last, requests)
    assert make_llm(url).complete([]) == "Hello ρ"
    path, authorization, body = requests[0]
    assert path == "/chat/completions" and authorization == "Bearer secret" and body["stream"] is True


@pytest.mark.parametrize("status, body, message", [
    (400, '[{"error": {"message": "bad key"}}]', "bad key"),
    (429, '{"error": {"message": "quota"}}', "free limit reached"),
    (500, "broken", "broken"),
    (200, event("Hel") + 'data: {"error": {"message": "crashed"}}\n\n', "crashed"),
])
def test_errors(status, body, message):
    with pytest.raises(LLMError, match=message):
        make_llm(serve(status, body)).complete([])


def test_slow_service(monkeypatch):
    monkeypatch.setattr(llm, "TIMEOUT_SECONDS", 0.2)
    with pytest.raises(LLMError, match="did not answer in time"):
        make_llm(serve(200, "", delay=0.6)).complete([])


def test_no_connection():
    with pytest.raises(LLMError, match="Cannot reach"):
        make_llm("http://127.0.0.1:1").complete([])


def test_api_key_from_environment_or_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    monkeypatch.delenv("TEST_KEY", raising=False)
    assert read_api_key("TEST_KEY", env_file) is None
    env_file.write_text('# comment\nOTHER=1\nTEST_KEY = "abc"\n', encoding="utf-8")
    assert read_api_key("TEST_KEY", env_file) == "abc"
    monkeypatch.setenv("TEST_KEY", "xyz")
    assert read_api_key("TEST_KEY", env_file) == "xyz"
