"""
Unit tests for core/reranking/reranker.py.

No network and no API key needed: a fake client replaces the external API.
Run from the repository root:
    python -m unittest core.reranking.tests.test_reranker -v
"""

import unittest

from core.reranking.client import RerankError
from core.reranking.config import RerankerConfig
from core.reranking.models import RerankRequest, RetrievedItem
from unittest import mock

from core.reranking.client import RerankClient
from core.reranking.reranker import (Reranker, build_document_text,
                                     rerank_results)


class FakeClient:
    """Returns a fixed list of (index, score) pairs, or raises an error."""

    def __init__(self, pairs=None, error=None):
        self.pairs = pairs or []
        self.error = error
        self.calls = []

    def rerank(self, query, documents, top_n=None):
        self.calls.append((query, list(documents), top_n))
        if self.error:
            raise self.error
        return self.pairs


def make_config(**overrides):
    values = dict(api_key="test", base_url="http://x", model="fake-model",
                  enabled=True)
    values.update(overrides)
    return RerankerConfig(**values)


def make_items():
    return [
        RetrievedItem(id="a1", score=0.9, payload={
            "role_normalized": "Data Analyst", "domain": "data",
            "skills_required": ["sql", "excel"], "city": "Tehran"}),
        RetrievedItem(id="b2", score=0.8, payload={
            "role_normalized": "Backend Developer", "domain": "software",
            "skills_required": ["python", "django"]}),
        RetrievedItem(id=3, score=0.7, payload={
            "role_normalized": "ML Engineer", "domain": "ai",
            "skills_required": ["pytorch"]}),
    ]


class RerankerTests(unittest.TestCase):
    def test_reorders_and_keeps_id_and_payload(self):
        client = FakeClient(pairs=[(2, 0.95), (0, 0.40), (1, 0.10)])
        reranker = Reranker(make_config(), client)
        items = make_items()
        response = reranker.rerank(RerankRequest(query="ml job", results=items))

        self.assertFalse(response.fallback_used)
        self.assertEqual([r.id for r in response.results], [3, "a1", "b2"])
        self.assertEqual([r.rank for r in response.results], [1, 2, 3])
        self.assertEqual(response.results[1].payload, items[0].payload)
        self.assertEqual(response.results[0].retrieval_score, 0.7)
        self.assertEqual(response.results[0].rerank_score, 0.95)

    def test_limits_output_count(self):
        client = FakeClient(pairs=[(2, 0.9), (1, 0.5), (0, 0.1)])
        reranker = Reranker(make_config(), client)
        request = RerankRequest(query="q", results=make_items(), top_n_output=2)
        response = reranker.rerank(request)
        self.assertEqual(len(response.results), 2)
        self.assertEqual(client.calls[0][2], 2)

    def test_limits_input_count(self):
        client = FakeClient(pairs=[(0, 0.9), (1, 0.5)])
        reranker = Reranker(make_config(), client)
        request = RerankRequest(query="q", results=make_items(), top_n_input=2)
        reranker.rerank(request)
        self.assertEqual(len(client.calls[0][1]), 2)

    def test_fallback_keeps_original_order_on_error(self):
        client = FakeClient(error=RerankError("boom", "transient"))
        reranker = Reranker(make_config(), client)
        request = RerankRequest(query="q", results=make_items(), top_n_output=2)
        response = reranker.rerank(request)
        self.assertTrue(response.fallback_used)
        self.assertEqual([r.id for r in response.results], ["a1", "b2"])

    def test_no_fallback_raises_error(self):
        client = FakeClient(error=RerankError("boom", "fatal"))
        reranker = Reranker(make_config(), client, fallback_on_error=False)
        with self.assertRaises(RerankError):
            reranker.rerank(RerankRequest(query="q", results=make_items()))

    def test_empty_results_do_not_call_api(self):
        client = FakeClient()
        reranker = Reranker(make_config(), client)
        response = reranker.rerank(RerankRequest(query="q", results=[]))
        self.assertEqual(response.results, [])
        self.assertEqual(client.calls, [])

    def test_document_text_uses_configured_fields(self):
        item = make_items()[0]
        text = build_document_text(item, ("role_normalized", "skills_required"))
        self.assertIn("role_normalized: Data Analyst", text)
        self.assertIn("skills_required: sql, excel", text)
        self.assertNotIn("city", text)

    def test_empty_api_result_falls_back_to_original_order(self):
        client = FakeClient(pairs=[])
        reranker = Reranker(make_config(), client)
        response = reranker.rerank(RerankRequest(query="q", results=make_items()))
        self.assertTrue(response.fallback_used)
        self.assertEqual(response.fallback_reason, "empty_results")
        self.assertEqual([r.id for r in response.results], ["a1", "b2", 3])

    def test_empty_api_result_can_raise_when_fallback_is_off(self):
        reranker = Reranker(make_config(), FakeClient(pairs=[]),
                            fallback_on_error=False)
        with self.assertRaises(RerankError):
            reranker.rerank(RerankRequest(query="q", results=make_items()))

    def test_client_treats_empty_results_as_transient_error(self):
        class EmptyApi(RerankClient):
            def _post_once(self, payload):
                return {"results": []}

        config = make_config(max_retries=1, backoff_seconds=0)
        with self.assertRaises(RerankError) as caught:
            EmptyApi(config).rerank("q", ["doc"])
        self.assertEqual(caught.exception.kind, "transient")

    def test_out_of_range_index_falls_back(self):
        client = FakeClient(pairs=[(99, 0.9)])
        reranker = Reranker(make_config(), client)
        response = reranker.rerank(RerankRequest(query="q", results=make_items()))
        self.assertTrue(response.fallback_used)
        self.assertEqual(response.fallback_reason, "unexpected_error")

    def test_unexpected_client_error_falls_back(self):
        client = FakeClient(error=ValueError("bug"))
        reranker = Reranker(make_config(), client)
        response = reranker.rerank(RerankRequest(query="q", results=make_items()))
        self.assertTrue(response.fallback_used)
        self.assertEqual(response.fallback_reason, "unexpected_error")

    def test_disabled_module_keeps_order_and_never_calls_api(self):
        client = FakeClient(pairs=[(2, 0.9)])
        reranker = Reranker(make_config(enabled=False), client)
        response = reranker.rerank(RerankRequest(query="q", results=make_items()))
        self.assertEqual(client.calls, [])
        self.assertTrue(response.fallback_used)
        self.assertEqual(response.fallback_reason, "disabled")
        self.assertEqual([r.id for r in response.results], ["a1", "b2", 3])

    def test_api_error_reason_is_reported(self):
        client = FakeClient(error=RerankError("boom", "transient"))
        reranker = Reranker(make_config(), client)
        response = reranker.rerank(RerankRequest(query="q", results=make_items()))
        self.assertEqual(response.fallback_reason, "api_error:transient")

    def test_ads_without_text_are_not_sent_and_come_last(self):
        client = FakeClient(pairs=[(1, 0.9), (0, 0.4)])
        reranker = Reranker(make_config(), client)
        items = make_items()
        items.insert(1, RetrievedItem(id="empty", score=0.85, payload={}))
        response = reranker.rerank(RerankRequest(query="q", results=items,
                                                 top_n_output=4))
        self.assertEqual(len(client.calls[0][1]), 3)
        self.assertFalse(response.fallback_used)
        self.assertEqual([r.id for r in response.results],
                         ["b2", "a1", "empty"])
        self.assertEqual(response.results[-1].rerank_score, 0.0)

    def test_all_ads_without_text_fall_back(self):
        client = FakeClient(pairs=[(0, 0.9)])
        reranker = Reranker(make_config(), client)
        items = [RetrievedItem(id=1, payload={}), RetrievedItem(id=2, payload={})]
        response = reranker.rerank(RerankRequest(query="q", results=items))
        self.assertEqual(client.calls, [])
        self.assertTrue(response.fallback_used)
        self.assertEqual(response.fallback_reason, "no_text")

    def test_rerank_results_never_raises_on_bad_input(self):
        with mock.patch.object(RerankerConfig, "from_env",
                               return_value=make_config(enabled=False)):
            output = rerank_results("q", [{"bad": 1}, "not a dict"])
        self.assertTrue(output["fallback_used"])
        self.assertEqual(output["fallback_reason"], "invalid_input")

    def test_rerank_results_accepts_point_id_and_is_disabled_by_default(self):
        items = [{"point_id": "p1", "score": 0.9, "payload": {"text": "x"}},
                 {"id": "p2", "score": 0.5, "payload": {}}]
        # Isolated from the developer's real .env (which may enable the API).
        with mock.patch.object(RerankerConfig, "from_env",
                               return_value=make_config(enabled=False)):
            output = rerank_results("q", items)
        self.assertEqual([r["id"] for r in output["results"]], ["p1", "p2"])
        self.assertEqual(output["fallback_reason"], "disabled")

    def test_parses_real_avalai_response_shape(self):
        # Shape returned by api.avalai.ir/v1/rerank (qwen3-rerank): "data" list.
        body = {"object": "list", "data": [
            {"object": "rerank_result", "index": 1, "relevance_score": 0.709},
            {"object": "rerank_result", "index": 0, "relevance_score": 0.361},
            {"object": "rerank_result", "index": 2, "relevance_score": 0.217}],
            "model": "qwen3-rerank", "usage": {"prompt_tokens": 67, "total_tokens": 67},
            "estimated_cost": {"unit": "0.0000067000", "irt": 1.96}}
        self.assertEqual(RerankClient._parse(body, 3),
                         [(1, 0.709), (0, 0.361), (2, 0.217)])

    def test_client_records_provider_usage(self):
        body = {"data": [{"index": 0, "relevance_score": 0.5}],
                "usage": {"total_tokens": 67},
                "estimated_cost": {"unit": "0.0000067000", "irt": 1.96}}

        class FakeApi(RerankClient):
            def _post_once(self, payload):
                return body

        client = FakeApi(make_config())
        client.rerank("q", ["doc"])
        client.rerank("q", ["doc"])
        self.assertEqual(client.usage["calls"], 2)
        self.assertEqual(client.usage["tokens"], 134)
        self.assertAlmostEqual(client.usage["cost_usd"], 0.0000134)
        self.assertAlmostEqual(client.usage["cost_irt"], 3.92)

    def test_none_score_and_payload_from_qdrant_are_accepted(self):
        item = RetrievedItem(id="u1", score=None, payload=None)
        self.assertEqual(item.score, 0.0)
        self.assertEqual(item.payload, {})

    def test_accepts_ad_id_from_the_retrieval_service(self):
        # Real Retrieval output (PR #22): ad_id, score, payload
        raw = [{"ad_id": "ad-1", "score": 0.85,
                "payload": {"role_normalized": "Data Analyst"}},
               {"ad_id": "ad-2", "score": 0.40,
                "payload": {"role_normalized": "ML Engineer"}}]
        items = [RetrievedItem(**item) for item in raw]
        client = FakeClient(pairs=[(1, 0.9), (0, 0.2)])
        response = Reranker(make_config(), client).rerank(
            RerankRequest(query="q", results=items))
        self.assertFalse(response.fallback_used)
        self.assertEqual([r.id for r in response.results], ["ad-2", "ad-1"])
        self.assertEqual(response.results[0].retrieval_score, 0.40)
        self.assertEqual(response.results[0].rerank_score, 0.9)
        self.assertEqual(response.results[0].payload,
                         {"role_normalized": "ML Engineer"})

    def test_id_point_id_and_ad_id_are_all_valid_identifiers(self):
        for key in ("id", "point_id", "ad_id"):
            self.assertEqual(RetrievedItem(**{key: "x"}).id, "x")
            self.assertEqual(RetrievedItem(**{key: 7}).id, 7)

    def test_rerank_results_keeps_ad_id_values_in_the_original_order(self):
        import unittest.mock
        raw = [{"ad_id": "ad-1", "score": 0.85, "payload": {"text": "x"}},
               {"ad_id": "ad-2", "score": 0.40, "payload": {}}]
        with unittest.mock.patch.object(
                RerankerConfig, "from_env",
                return_value=make_config(enabled=False)):
            output = rerank_results("q", raw)
        self.assertEqual([r["id"] for r in output["results"]],
                         ["ad-1", "ad-2"])

    def test_accepts_point_id_name(self):
        item = RetrievedItem(point_id="p9", score=0.5, payload={"text": "x"})
        self.assertEqual(item.id, "p9")
        item = RetrievedItem(id=7, payload={})
        self.assertEqual(item.id, 7)

    def test_document_text_falls_back_to_all_fields(self):
        item = RetrievedItem(id=1, payload={"title": "Some Title"})
        text = build_document_text(item, ("role_normalized",))
        self.assertEqual(text, "title: Some Title")


if __name__ == "__main__":
    unittest.main()
