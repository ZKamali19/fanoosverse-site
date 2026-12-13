"""
Connection between the chat API and the RAG pipeline (core/api).

The API only depends on the small RagClient interface:

    answer(query, history, session_id) -> RagAnswer(answer, sources)

Two implementations are provided:
    MockRagClient  A fake RAG that searches a few ads by keyword. It lets the
                   API and the frontend be built and tested before the real
                   RAG exists.
    HttpRagClient  Calls the real RAG service over HTTP.

Contract with the real RAG service (to be confirmed with the RAG owner):

    POST {API_RAG_BASE_URL}{API_RAG_ENDPOINT}
    request : {"query": str, "session_id": str,
               "history": [{"role": "user"|"assistant", "content": str}],
               "top_k": int}
    response: {"answer": str,
               "sources": [{"id", "title", "organization", "location",
                            "snippet", "score"}]}

Sources may also be raw reranker output items ({"id", "rerank_score",
"payload": {...}}); normalize_source() converts both shapes.
"""

import json
import re
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

SNIPPET_CHARS = 240


class RagError(Exception):
    """Failure of the RAG call. kind: timeout, unavailable or bad_response."""

    def __init__(self, message, kind="unavailable"):
        super().__init__(message)
        self.kind = kind


@dataclass
class RagAnswer:
    answer: str
    sources: list = field(default_factory=list)


def _text(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(part) for part in value if part is not None)
    return str(value).strip()


def normalize_source(raw):
    """Convert one RAG source (flat or reranker-style) to the API shape."""
    if not isinstance(raw, dict):
        raise RagError("Source item is not an object", "bad_response")
    payload = raw.get("payload") if isinstance(raw.get("payload"), dict) else {}

    def pick(*names):
        for name in names:
            for container in (raw, payload):
                value = _text(container.get(name))
                if value:
                    return value
        return ""

    score = raw.get("rerank_score", raw.get("score"))
    return {
        "id": raw.get("id", raw.get("point_id", raw.get("document_id", ""))),
        "title": pick("title", "role_title", "role_normalized"),
        "organization": pick("organization"),
        "location": pick("location"),
        "snippet": pick("snippet", "text")[:SNIPPET_CHARS],
        "score": float(score) if isinstance(score, (int, float)) else None,
    }


class HttpRagClient:
    """Calls the real RAG service."""

    def __init__(self, base_url, endpoint, api_key="", timeout=60.0, top_k=5):
        self.url = base_url.rstrip("/") + endpoint
        self.api_key = api_key
        self.timeout = timeout
        self.top_k = top_k

    def answer(self, query, history, session_id):
        body = json.dumps({"query": query, "session_id": session_id,
                           "history": history, "top_k": self.top_k},
                          ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = urllib.request.Request(self.url, data=body, method="POST",
                                         headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (socket.timeout, TimeoutError) as err:
            raise RagError("RAG service timed out", "timeout") from err
        except urllib.error.HTTPError as err:
            raise RagError("RAG service returned HTTP " + str(err.code),
                           "unavailable") from err
        except urllib.error.URLError as err:
            if isinstance(err.reason, (socket.timeout, TimeoutError)):
                raise RagError("RAG service timed out", "timeout") from err
            raise RagError("RAG service is not reachable",
                           "unavailable") from err
        except (json.JSONDecodeError, UnicodeDecodeError) as err:
            raise RagError("RAG response is not valid JSON",
                           "bad_response") from err

        if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
            raise RagError("RAG response has no answer text", "bad_response")
        sources = data.get("sources") or []
        if not isinstance(sources, list):
            raise RagError("RAG sources are not a list", "bad_response")
        return RagAnswer(data["answer"],
                         [normalize_source(item) for item in sources])


# ---------------------------------------------------------------- mock RAG

BUILTIN_ADS = [
    {"point_id": "demo-1", "payload": {
        "role_normalized": "Machine Learning Engineer", "organization": "Demo Co A",
        "location": ["Tehran"], "seniority": ["senior"], "work_mode": ["onsite"],
        "domain": "AI/ML", "skills_required": ["Python", "PyTorch", "Machine Learning"],
        "text": "استخدام مهندس یادگیری ماشین با تجربه آموزش و استقرار مدل‌ها."}},
    {"point_id": "demo-2", "payload": {
        "role_normalized": "Data Analyst", "organization": "Demo Co B",
        "location": ["Tehran"], "seniority": ["mid"], "work_mode": ["onsite"],
        "domain": "Data Analytics", "skills_required": ["SQL", "Excel", "Power BI"],
        "text": "تحلیلگر داده با تسلط به SQL و ساخت داشبورد."}},
    {"point_id": "demo-3", "payload": {
        "role_normalized": "AI Engineer", "organization": "Demo Co C",
        "location": ["Remote"], "seniority": ["mid"], "work_mode": ["remote"],
        "domain": "AI/ML", "skills_required": ["Python", "LLM", "RAG", "Docker"],
        "text": "مهندس هوش مصنوعی برای ساخت سامانه‌های پرسش و پاسخ مبتنی بر LLM و RAG."}},
    {"point_id": "demo-4", "payload": {
        "role_normalized": "Speech AI Engineer", "organization": "Demo Co D",
        "location": ["Isfahan"], "seniority": ["junior"], "work_mode": ["onsite"],
        "domain": "AI/ML", "skills_required": ["Python", "Speech Recognition"],
        "text": "مهندس هوش مصنوعی گفتار، تشخیص و تولید صدا."}},
    {"point_id": "demo-5", "payload": {
        "role_normalized": "Senior Data Scientist", "organization": "Demo Co E",
        "location": ["Tehran"], "seniority": ["senior"], "work_mode": ["hybrid"],
        "domain": "Data Science", "skills_required": ["Python", "SQL", "Statistics"],
        "text": "دانشمند داده ارشد برای مدل‌سازی و آزمایش‌های آماری."}},
]

# Tiny Persian-to-English hints so Persian questions can match English fields.
HINTS = {
    "یادگیری": "learning", "ماشین": "machine", "هوش": "ai", "مصنوعی": "ai",
    "داده": "data", "تحلیلگر": "analyst", "دانشمند": "scientist",
    "پایتون": "python", "ارشد": "senior", "جونیور": "junior", "کارآموز": "intern",
    "دورکار": "remote", "دورکاری": "remote", "گفتار": "speech", "صوت": "speech",
    "مهندس": "engineer", "برنامه‌نویس": "developer", "تهران": "tehran",
    "اصفهان": "isfahan", "زبان": "nlp", "طبیعی": "nlp", "بینایی": "vision",
}


def _words(text):
    return set(re.findall(r"[\w\u200c]+", str(text).lower()))


class MockRagClient:
    """Fake RAG for development: keyword search over a few ads."""

    def __init__(self, ads_path="", top_k=3):
        self.top_k = top_k
        self.ads = self._load(ads_path)

    @staticmethod
    def _load(path):
        if path and Path(path).is_file():
            ads = []
            with open(path, encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        record = json.loads(line)
                        ads.append({"point_id": record.get("point_id"),
                                    "payload": record.get("payload", {})})
            if ads:
                return ads
        return BUILTIN_ADS

    def _score(self, query_words, ad):
        payload = ad["payload"]
        haystack = _words(" ".join(_text(payload.get(name)) for name in (
            "role_normalized", "domain", "skills_required", "tools",
            "seniority", "work_mode", "location", "text")))
        return len(query_words & haystack)

    def answer(self, query, history, session_id):
        query_words = _words(query)
        query_words |= {HINTS[word] for word in query_words if word in HINTS}
        ranked = sorted(((self._score(query_words, ad), index)
                         for index, ad in enumerate(self.ads)),
                        key=lambda pair: (-pair[0], pair[1]))
        top = [(score, self.ads[index]) for score, index in ranked
               if score > 0][:self.top_k]
        if not top:
            return RagAnswer("آگهی مرتبطی برای این پرسش پیدا نشد. "
                             "می‌توانید با کلمه‌های دیگری بپرسید.", [])
        lines = []
        sources = []
        for number, (score, ad) in enumerate(top, start=1):
            source = normalize_source({"id": ad["point_id"],
                                       "payload": ad["payload"],
                                       "score": float(score)})
            sources.append(source)
            lines.append(f"{number}. {source['title']} در {source['organization']}"
                         f" ({source['location']}) [{number}]")
        text = ("(پاسخ آزمایشی، سامانه واقعی هنوز وصل نشده است) "
                f"{len(top)} آگهی مرتبط پیدا شد:\n" + "\n".join(lines))
        return RagAnswer(text, sources)


def build_rag_client(settings):
    """Create the RAG client selected by the settings."""
    if settings.rag_mode == "http":
        if not settings.rag_base_url:
            raise RuntimeError("API_RAG_MODE=http requires API_RAG_BASE_URL")
        return HttpRagClient(settings.rag_base_url, settings.rag_endpoint,
                             settings.rag_api_key, settings.rag_timeout)
    return MockRagClient(settings.mock_ads_path)
