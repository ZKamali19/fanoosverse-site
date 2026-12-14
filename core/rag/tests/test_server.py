"""
Module: test_server.py
Description: Tests of the HTTP service with a test client and a fake pipeline.
"""
from fastapi.testclient import TestClient

from core.rag import server
from core.rag.schemas import ErrorCode, RAGError, RAGResponse, RAGStatus, Source

client = TestClient(server.app)


def fake_answer(response):
    def _call(request):
        return response

    return _call


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_success_is_mapped_to_the_chat_shape(monkeypatch):
    response = RAGResponse(
        status=RAGStatus.SUCCESS,
        answer="needs FastAPI [mock_001]",
        sources=[Source(document_id="mock_001", role_title="Dev", url="https://example.com/1",
                        score=0.9, organization="Acme", location="Tehran", snippet="We are hiring")],
    )
    monkeypatch.setattr(server, "answer_question", fake_answer(response))
    res = client.post("/answer", json={"query": "python", "session_id": "s1", "history": [], "top_k": 5})
    assert res.status_code == 200
    body = res.json()
    assert body["answer"] == "needs FastAPI [mock_001]"
    assert body["sources"][0] == {
        "id": "mock_001", "title": "Dev", "organization": "Acme", "location": "Tehran",
        "snippet": "We are hiring", "score": 0.9, "url": "https://example.com/1",
    }


def test_insufficient_info_is_not_an_http_error(monkeypatch):
    response = RAGResponse(status=RAGStatus.INSUFFICIENT_INFO, answer="not enough info")
    monkeypatch.setattr(server, "answer_question", fake_answer(response))
    res = client.post("/answer", json={"query": "salary?"})
    assert res.status_code == 200
    assert res.json()["sources"] == []


def test_llm_timeout_gives_504(monkeypatch):
    response = RAGResponse(status=RAGStatus.ERROR,
                           error=RAGError(code=ErrorCode.LLM_TIMEOUT, message="slow"))
    monkeypatch.setattr(server, "answer_question", fake_answer(response))
    res = client.post("/answer", json={"query": "python"})
    assert res.status_code == 504
    assert res.json()["error"]["code"] == "llm_timeout"


def test_retrieval_failure_gives_502(monkeypatch):
    response = RAGResponse(status=RAGStatus.ERROR,
                           error=RAGError(code=ErrorCode.RETRIEVAL_FAILED, message="down"))
    monkeypatch.setattr(server, "answer_question", fake_answer(response))
    res = client.post("/answer", json={"query": "python"})
    assert res.status_code == 502


def test_blank_query_is_rejected():
    res = client.post("/answer", json={"query": "   "})
    assert res.status_code == 422


def test_history_is_accepted_and_extra_fields_are_ignored(monkeypatch):
    seen = {}

    def _call(request):
        seen["request"] = request
        return RAGResponse(status=RAGStatus.INSUFFICIENT_INFO, answer="x")

    monkeypatch.setattr(server, "answer_question", _call)
    res = client.post("/answer", json={"query": "q", "extra": 1,
                                       "history": [{"role": "user", "content": "hi"}]})
    assert res.status_code == 200
    assert seen["request"].history[0].content == "hi"
