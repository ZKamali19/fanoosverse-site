"""Tests for the text builder: structured text and full text."""

from core.embedding.text_builder import build_full_text, build_structured_text


def test_structured_skips_empty_and_joins_lists():
    ad = {"role_normalized": "Data Engineer", "seniority": ["senior"],
          "skills_required": ["SQL", "Python"], "skills_preferred": [], "tools": None}
    text = build_structured_text(ad)
    assert text == "Role: Data Engineer\nSeniority: senior\nRequired skills: SQL, Python"


def test_full_text_is_unchanged_apart_from_strip():
    assert build_full_text({"text": "  hello\nworld "}) == "hello\nworld"


def test_empty_ad_gives_empty_texts():
    assert build_structured_text({}) == ""
    assert build_full_text({}) == ""
