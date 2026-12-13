"""
Tests of the chat API (core/api) with a fake RAG client and a temporary DB.

No network and no API key needed. Requires httpx (used by the test client).
Run from the repository root:
    python -m unittest core.api.tests.test_api -v
"""

import json
import tempfile
import threading
import time
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

from core.api.main import create_app
from core.api.rag_client import (HttpRagClient, MockRagClient, RagAnswer,
                                 RagError, normalize_source)
from core.api.settings import Settings


class FakeRag:
    def __init__(self, error=None):
        self.error = error
        self.calls = []

    def answer(self, query, history, session_id):
        self.calls.append((query, list(history), session_id))
        if self.error:
            raise self.error
        source = {"id": "x1", "title": "ML Engineer", "organization": "Acme",
                  "location": "Tehran", "snippet": "text", "score": 0.9}
        return RagAnswer("answer to: " + query, [source])


class ApiTests(unittest.TestCase):
    def make_client(self, rag=None, **overrides):
        folder = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(folder, True))
        values = dict(db_path=str(Path(folder) / "t.sqlite3"),
                      frontend_dir=str(Path(folder) / "none"))
        values.update(overrides)
        self.rag = rag or FakeRag()
        app = create_app(Settings(**values), rag=self.rag)
        return TestClient(app)

    def test_health(self):
        client = self.make_client()
        self.assertEqual(client.get("/api/health").json()["status"], "ok")

    def test_chat_creates_session_and_returns_sources(self):
        client = self.make_client()
        data = client.post("/api/chat", json={"message": "hello"}).json()
        self.assertTrue(data["session_id"])
        self.assertEqual(data["answer"], "answer to: hello")
        self.assertEqual(data["sources"][0]["title"], "ML Engineer")

    def test_history_is_stored_and_sent_to_rag(self):
        client = self.make_client()
        first = client.post("/api/chat", json={"message": "one"}).json()
        sid = first["session_id"]
        client.post("/api/chat", json={"message": "two", "session_id": sid})
        history_sent = self.rag.calls[1][1]
        self.assertEqual([m["content"] for m in history_sent],
                         ["one", "answer to: one"])
        stored = client.get(f"/api/sessions/{sid}/messages").json()["messages"]
        self.assertEqual([m["role"] for m in stored],
                         ["user", "assistant", "user", "assistant"])
        self.assertEqual(stored[1]["sources"][0]["id"], "x1")

    def test_unknown_session_is_404(self):
        client = self.make_client()
        response = client.post("/api/chat",
                               json={"message": "hi", "session_id": "nope"})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "session_not_found")

    def test_blank_and_missing_message_are_422(self):
        client = self.make_client()
        for body in ({"message": "   "}, {"message": ""}, {}):
            response = client.post("/api/chat", json=body)
            self.assertEqual(response.status_code, 422)
            self.assertEqual(response.json()["error"]["code"], "invalid_request")

    def test_too_long_message(self):
        client = self.make_client(max_message_chars=10)
        response = client.post("/api/chat", json={"message": "x" * 11})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error"]["code"], "message_too_long")

    def test_rag_timeout_is_504_and_nothing_is_stored(self):
        client = self.make_client(FakeRag(RagError("slow", "timeout")))
        sid = client.post("/api/sessions").json()["session_id"]
        response = client.post("/api/chat",
                               json={"message": "hi", "session_id": sid})
        self.assertEqual(response.status_code, 504)
        self.assertEqual(response.json()["error"]["code"], "rag_timeout")
        messages = client.get(f"/api/sessions/{sid}/messages").json()["messages"]
        self.assertEqual(messages, [])

    def test_rag_unavailable_is_502(self):
        client = self.make_client(FakeRag(RagError("down", "unavailable")))
        response = client.post("/api/chat", json={"message": "hi"})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["error"]["code"], "rag_unavailable")

    def test_delete_session(self):
        client = self.make_client()
        sid = client.post("/api/sessions").json()["session_id"]
        self.assertEqual(client.delete(f"/api/sessions/{sid}").status_code, 200)
        self.assertEqual(client.delete(f"/api/sessions/{sid}").status_code, 404)

    def test_unknown_route_uses_error_format(self):
        client = self.make_client()
        response = client.get("/api/nothing")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["error"]["code"], "not_found")


class RagClientTests(unittest.TestCase):
    def test_normalize_reranker_style_item(self):
        raw = {"id": 7, "rerank_score": 0.8, "retrieval_score": 0.5,
               "payload": {"role_normalized": "Data Analyst",
                           "organization": "Acme", "location": ["Tehran"],
                           "text": "x" * 500}}
        source = normalize_source(raw)
        self.assertEqual(source["id"], 7)
        self.assertEqual(source["title"], "Data Analyst")
        self.assertEqual(source["location"], "Tehran")
        self.assertEqual(source["score"], 0.8)
        self.assertEqual(len(source["snippet"]), 240)

    def test_mock_finds_persian_query_and_handles_no_match(self):
        mock = MockRagClient()
        found = mock.answer("مهندس یادگیری ماشین", [], "s")
        self.assertTrue(found.sources)
        self.assertIn("Machine Learning", found.sources[0]["title"])
        empty = mock.answer("qqqqq zzzzz", [], "s")
        self.assertEqual(empty.sources, [])


class HttpRagClientTests(unittest.TestCase):
    """HttpRagClient against a tiny local HTTP server (no internet)."""

    def serve(self, handler_class):
        server = HTTPServer(("127.0.0.1", 0), handler_class)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.shutdown)
        return "http://127.0.0.1:%d" % server.server_address[1]

    @staticmethod
    def handler(status=200, body=None, delay=0.0, seen=None):
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                if seen is not None:
                    seen.append(json.loads(self.rfile.read(length)))
                    seen.append(self.headers.get("Authorization"))
                time.sleep(delay)
                payload = body if isinstance(body, bytes) else json.dumps(
                    body, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass
        return Handler

    def test_success_with_reranker_style_sources(self):
        seen = []
        body = {"answer": "ok", "sources": [
            {"id": 1, "rerank_score": 0.7,
             "payload": {"role_normalized": "Data Analyst"}}]}
        base = self.serve(self.handler(body=body, seen=seen))
        client = HttpRagClient(base, "/answer", api_key="k", timeout=5)
        result = client.answer("q", [{"role": "user", "content": "a"}], "s1")
        self.assertEqual(result.answer, "ok")
        self.assertEqual(result.sources[0]["title"], "Data Analyst")
        self.assertEqual(seen[0]["query"], "q")
        self.assertEqual(seen[0]["session_id"], "s1")
        self.assertEqual(seen[1], "Bearer k")

    def test_timeout(self):
        base = self.serve(self.handler(body={"answer": "x"}, delay=1.5))
        client = HttpRagClient(base, "/answer", timeout=0.3)
        with self.assertRaises(RagError) as caught:
            client.answer("q", [], "s")
        self.assertEqual(caught.exception.kind, "timeout")

    def test_http_error_and_bad_json(self):
        base = self.serve(self.handler(status=500, body={"x": 1}))
        with self.assertRaises(RagError) as caught:
            HttpRagClient(base, "/answer", timeout=2).answer("q", [], "s")
        self.assertEqual(caught.exception.kind, "unavailable")
        base = self.serve(self.handler(body=b"not json"))
        with self.assertRaises(RagError) as caught:
            HttpRagClient(base, "/answer", timeout=2).answer("q", [], "s")
        self.assertEqual(caught.exception.kind, "bad_response")
        base = self.serve(self.handler(body={"no_answer": True}))
        with self.assertRaises(RagError) as caught:
            HttpRagClient(base, "/answer", timeout=2).answer("q", [], "s")
        self.assertEqual(caught.exception.kind, "bad_response")

    def test_server_down(self):
        # A refused connection is simulated: on Windows a real closed port
        # can take seconds to fail and would be reported as a timeout.
        refused = urllib.error.URLError(ConnectionRefusedError("refused"))
        client = HttpRagClient("http://127.0.0.1:9", "/answer", timeout=2)
        with mock.patch("urllib.request.urlopen", side_effect=refused):
            with self.assertRaises(RagError) as caught:
                client.answer("q", [], "s")
        self.assertEqual(caught.exception.kind, "unavailable")


if __name__ == "__main__":
    unittest.main()
