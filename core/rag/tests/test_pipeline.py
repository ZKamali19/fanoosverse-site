"""
Module: test_pipeline.py
Description: Pipeline tests with a fake LLM: success, citation checks and error paths.
"""
from core.rag import pipeline
from core.rag.llm_client import LLMError, LLMResult
from core.rag.retriever_client import MockRetriever, RetrievalError
from core.rag.schemas import ErrorCode, RAGRequest, RAGStatus

QUERY = "python backend developer"


def fake_llm(text, input_tokens=10, output_tokens=5):
    def _call(system_prompt, user_prompt):
        return LLMResult(text=text, input_tokens=input_tokens, output_tokens=output_tokens)
    return _call


def ask(query=QUERY, **kwargs):
    return pipeline.answer_question(RAGRequest(query=query), retriever=MockRetriever(), **kwargs)


def test_good_answer_has_sources(monkeypatch):
    text = '{"enough_info": true, "answer": "Needs FastAPI [mock_001]", "cited_ids": ["mock_001"]}'
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(text))
    res = ask()
    assert res.status == RAGStatus.SUCCESS
    assert [s.document_id for s in res.sources] == ["mock_001"]
    assert res.sources[0].url == "https://example.com/jobs/mock_001"
    assert res.usage.input_tokens == 10


def test_invented_id_is_removed(monkeypatch):
    text = '{"enough_info": true, "answer": "x", "cited_ids": ["mock_001", "fake_999", "mock_001"]}'
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(text))
    res = ask()
    assert res.status == RAGStatus.SUCCESS
    assert [s.document_id for s in res.sources] == ["mock_001"]


def test_only_invented_ids_is_an_error(monkeypatch):
    text = '{"enough_info": true, "answer": "x", "cited_ids": ["fake_999"]}'
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(text))
    res = ask()
    assert res.status == RAGStatus.ERROR
    assert res.error.code == ErrorCode.LLM_BAD_RESPONSE
    assert res.usage.input_tokens == 10  # tokens were spent, so we still report them


def test_not_enough_info(monkeypatch):
    text = '{"enough_info": false, "answer": "no salary in the ad", "cited_ids": []}'
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(text))
    res = ask()
    assert res.status == RAGStatus.INSUFFICIENT_INFO
    assert res.sources == []


def test_broken_json(monkeypatch):
    monkeypatch.setattr(pipeline, "call_llm", fake_llm("this is not json"))
    res = ask()
    assert res.status == RAGStatus.ERROR
    assert res.error.code == ErrorCode.LLM_BAD_RESPONSE


def test_llm_timeout(monkeypatch):
    def boom(system_prompt, user_prompt):
        raise LLMError("timeout", "timeout")

    monkeypatch.setattr(pipeline, "call_llm", boom)
    res = ask()
    assert res.status == RAGStatus.ERROR
    assert res.error.code == ErrorCode.LLM_TIMEOUT


def test_no_ads_means_no_llm_call(monkeypatch):
    def should_not_run(system_prompt, user_prompt):
        raise AssertionError("LLM must not be called when nothing was retrieved")

    monkeypatch.setattr(pipeline, "call_llm", should_not_run)
    res = ask("chef cooking pizza")
    assert res.status == RAGStatus.INSUFFICIENT_INFO
    assert res.usage.input_tokens == 0


def test_retrieval_failure():
    class BrokenRetriever:
        def search(self, query, top_k):
            raise RetrievalError("qdrant is down")

    res = pipeline.answer_question(RAGRequest(query=QUERY), retriever=BrokenRetriever())
    assert res.status == RAGStatus.ERROR
    assert res.error.code == ErrorCode.RETRIEVAL_FAILED


def test_reranker_failure_keeps_going(monkeypatch):
    text = '{"enough_info": true, "answer": "x [mock_001]", "cited_ids": ["mock_001"]}'
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(text))

    def bad_reranker(query, ads):
        raise RuntimeError("reranker down")

    res = ask(reranker=bad_reranker)
    assert res.status == RAGStatus.SUCCESS
    
def test_request_accepts_session_and_history():
    req = RAGRequest(query="x", session_id="s1", history=[{"role": "user", "content": "hi"}])
    assert req.history[0].role == "user"


def test_sources_have_company_and_snippet(monkeypatch):
    text = '{"enough_info": true, "answer": "x [mock_001]", "cited_ids": ["mock_001"]}'
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(text))
    res = ask()
    assert res.sources[0].organization == "Example Tech"
    assert res.sources[0].snippet.startswith("We are hiring")

def test_invalid_id_inside_answer_text_is_an_error(monkeypatch):
    # cited_ids is valid, but the answer text cites an id that was never in the context
    text = '{"enough_info": true, "answer": "Needs FastAPI [mock_001] and Docker [fake_999]", "cited_ids": ["mock_001"]}'
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(text))
    res = ask()
    assert res.status == RAGStatus.ERROR
    assert res.error.code == ErrorCode.LLM_BAD_RESPONSE
    assert "fake_999" in res.error.message
    assert res.sources == []
    assert res.usage.input_tokens == 10  # the tokens were spent, so they are still reported


def test_several_ids_in_one_bracket_are_checked(monkeypatch):
    text = '{"enough_info": true, "answer": "Both fit [mock_001, fake_999]", "cited_ids": ["mock_001"]}'
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(text))
    res = ask()
    assert res.status == RAGStatus.ERROR
    assert "fake_999" in res.error.message


def test_valid_ids_inside_answer_text_are_accepted(monkeypatch):
    text = '{"enough_info": true, "answer": "A [mock_001] and B [mock_003]", "cited_ids": ["mock_001"]}'
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(text))
    res = ask()
    assert res.status == RAGStatus.SUCCESS
    assert [s.document_id for s in res.sources] == ["mock_001"]


def test_invalid_id_in_a_not_enough_info_answer_is_an_error(monkeypatch):
    text = '{"enough_info": false, "answer": "no salary, see [fake_999]", "cited_ids": []}'
    monkeypatch.setattr(pipeline, "call_llm", fake_llm(text))
    res = ask()
    assert res.status == RAGStatus.ERROR
    assert res.error.code == ErrorCode.LLM_BAD_RESPONSE
