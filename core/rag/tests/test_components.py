"""
Module: test_components.py
Description: Tests of the context builder and the prompt loader.
"""
import pytest

from core.rag.context_builder import build_context, clean_text, cut
from core.rag.prompt_loader import build_user_prompt, load_prompt
from core.rag.retriever_client import RetrievedAd


def make_ad(doc_id, text="hello world", **kwargs):
    return RetrievedAd(document_id=doc_id, text=text, **kwargs)


def test_clean_text_removes_extra_whitespace():
    assert clean_text("a   b\n\n c ") == "a b c"


def test_cut_keeps_short_text():
    assert cut("abc", 10) == "abc"


def test_cut_shortens_long_text():
    assert cut("a" * 50, 10) == "a" * 10 + "..."


def test_context_contains_id_and_fields():
    ad = make_ad("job_1", "some text", role_title="Dev", organization="X", location="Tehran")
    text, used = build_context([ad])
    assert "[job_1]" in text
    assert "Title: Dev" in text
    assert "Company: X" in text
    assert "Location: Tehran" in text
    assert [a.document_id for a in used] == ["job_1"]


def test_duplicate_ads_are_removed():
    ads = [make_ad("a"), make_ad("a"), make_ad("b")]
    _, used = build_context(ads)
    assert [a.document_id for a in used] == ["a", "b"]


def test_total_limit_drops_the_last_ads():
    ads = [make_ad("a", "x" * 300), make_ad("b", "y" * 300), make_ad("c", "z" * 300)]
    text, used = build_context(ads, max_chars_per_ad=300, max_total_chars=500)
    assert len(text) <= 500
    assert len(used) < 3


def test_system_prompt_loads():
    assert "enough_info" in load_prompt("system.md")


def test_missing_prompt_file():
    with pytest.raises(FileNotFoundError):
        load_prompt("does_not_exist.md")


def test_user_prompt_keeps_curly_braces():
    out = build_user_prompt("ad with {braces}", "question?")
    assert "{braces}" in out
    assert "question?" in out