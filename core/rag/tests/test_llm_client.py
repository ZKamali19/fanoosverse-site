"""
Module: test_llm_client.py
Description: Tests of retry, error types and cost reading in the LLM client, with a fake client.
"""
from types import SimpleNamespace

import pytest

from core.rag import llm_client
from core.rag.llm_client import LLMError


class FakeTimeout(Exception):
    pass


class FakeConnection(Exception):
    pass


class FakeRateLimit(Exception):
    pass


class FakeServerError(Exception):
    pass


class FakeStatusError(Exception):
    def __init__(self, status_code):
        super().__init__(f"status {status_code}")
        self.status_code = status_code


class FakeClient:
    # hands out the prepared steps one by one: an exception is raised, anything else is returned
    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = 0
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls += 1
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def good_response(text='{"ok": true}', finish_reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3),
    )


@pytest.fixture
def install(monkeypatch):
    monkeypatch.setenv("RAG_LLM_API_KEY", "test-key")
    monkeypatch.setenv("RAG_LLM_MAX_RETRIES", "3")
    monkeypatch.setattr(llm_client.time, "sleep", lambda seconds: None)

    fakes = {
        "APITimeoutError": FakeTimeout,
        "APIConnectionError": FakeConnection,
        "RateLimitError": FakeRateLimit,
        "InternalServerError": FakeServerError,
        "APIStatusError": FakeStatusError,
    }
    for name, cls in fakes.items():
        monkeypatch.setattr(llm_client.openai, name, cls)

    def _install(steps):
        client = FakeClient(steps)
        monkeypatch.setattr(llm_client, "OpenAI", lambda **kwargs: client)
        return client

    return _install


def test_success_on_first_try(install):
    client = install([good_response()])
    result = llm_client.call_llm("system", "user")
    assert result.text == '{"ok": true}'
    assert result.input_tokens == 7
    assert result.output_tokens == 3
    assert client.calls == 1


def test_connection_error_is_retried(install):
    client = install([FakeConnection("down"), FakeConnection("down"), good_response()])
    result = llm_client.call_llm("system", "user")
    assert result.text == '{"ok": true}'
    assert client.calls == 3


def test_rate_limit_is_retried(install):
    client = install([FakeRateLimit("slow down"), good_response()])
    llm_client.call_llm("system", "user")
    assert client.calls == 2


def test_timeout_every_time_gives_up(install):
    client = install([FakeTimeout("t")] * 4)
    with pytest.raises(LLMError) as err:
        llm_client.call_llm("system", "user")
    assert err.value.kind == "timeout"
    assert client.calls == 4  # first try + 3 retries


def test_wrong_key_is_not_retried(install):
    client = install([FakeStatusError(401)])
    with pytest.raises(LLMError) as err:
        llm_client.call_llm("system", "user")
    assert err.value.kind == "auth"
    assert client.calls == 1


def test_bad_request_is_not_retried(install):
    client = install([FakeStatusError(400)])
    with pytest.raises(LLMError) as err:
        llm_client.call_llm("system", "user")
    assert err.value.kind == "bad_response"
    assert client.calls == 1


def test_cut_off_answer_is_an_error(install):
    client = install([good_response(finish_reason="length")])
    with pytest.raises(LLMError) as err:
        llm_client.call_llm("system", "user")
    assert err.value.kind == "bad_response"
    assert client.calls == 1

def test_cost_is_read_when_the_api_reports_it(install):
    response = good_response()
    response.estimated_cost = {"unit": "0.0000153000", "irt": 4.5}
    install([response])
    assert llm_client.call_llm("system", "user").cost_usd == pytest.approx(0.0000153)


def test_cost_is_none_when_missing(install):
    install([good_response()])
    assert llm_client.call_llm("system", "user").cost_usd is None
