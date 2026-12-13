"""Tests for the embedding HTTP client: retry, backoff, fail-fast and response checks."""

from types import SimpleNamespace

import pytest

from core.embedding.client import EmbeddingClient, EmbeddingError

DIM = 4


def make_settings(**over):
    base = dict(api_key="k", url="http://x/embeddings", model="m", dimension=DIM,
                timeout_seconds=5, max_attempts=3, backoff_base_seconds=1,
                backoff_max_seconds=10, max_requests_per_minute=6000)
    base.update(over)
    return SimpleNamespace(**base)


class FakeResp:
    def __init__(self, status=200, body=None, headers=None, text=""):
        self.status_code, self._body = status, body
        self.headers, self.text = headers or {}, text

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


def ok_body(n, dim=DIM, shuffle=False):
    items = [{"index": i, "embedding": [float(i)] * dim} for i in range(n)]
    if shuffle:
        items.reverse()
    return {"data": items, "usage": {"prompt_tokens": 7, "total_tokens": 7}}


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), 0

    def post(self, *a, **k):
        self.calls += 1
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def make_client(responses, **over):
    sleeps = []
    session = FakeSession(responses)
    client = EmbeddingClient(make_settings(**over), session=session, sleep=sleeps.append)
    return client, session, sleeps


def test_success_keeps_input_order_and_usage():
    client, _, _ = make_client([FakeResp(200, ok_body(2, shuffle=True))])
    res = client.embed(["a", "b"])
    assert res.vectors[0] == [0.0] * DIM and res.vectors[1] == [1.0] * DIM
    assert res.total_tokens == 7


def test_retries_on_429_and_honors_retry_after():
    client, session, sleeps = make_client(
        [FakeResp(429, headers={"Retry-After": "3"}), FakeResp(200, ok_body(1))])
    client.embed(["a"])
    assert session.calls == 2 and 3.0 in sleeps


def test_fails_fast_on_400():
    client, session, _ = make_client([FakeResp(400, {"error": {"message": "bad"}})])
    with pytest.raises(EmbeddingError) as e:
        client.embed(["a"])
    assert e.value.status_code == 400 and session.calls == 1


def test_gives_up_after_max_attempts():
    client, session, _ = make_client([FakeResp(503)] * 3)
    with pytest.raises(EmbeddingError):
        client.embed(["a"])
    assert session.calls == 3


def test_wrong_dimension_and_wrong_count_are_errors():
    client, _, _ = make_client([FakeResp(200, ok_body(1, dim=DIM + 1))])
    with pytest.raises(EmbeddingError):
        client.embed(["a"])
    client, _, _ = make_client([FakeResp(200, ok_body(1))])
    with pytest.raises(EmbeddingError):
        client.embed(["a", "b"])


def test_empty_text_rejected():
    client, _, _ = make_client([])
    with pytest.raises(ValueError):
        client.embed(["a", "  "])
