"""
Module: context_builder.py
Description: Turns retrieved ads into the text sent to the LLM, with size limits.
"""
import re

from core.rag.retriever_client import RetrievedAd

# limits are in characters, not tokens (Persian text uses many tokens per word,
# so we stay conservative). We will check real token usage later.
MAX_CHARS_PER_AD = 1500
MAX_TOTAL_CHARS = 6000
MIN_CHARS_LEFT = 200  # not worth adding an ad if less room than this remains


def clean_text(text: str) -> str:
    # job ads come with lots of blank lines and extra spaces
    return re.sub(r"\s+", " ", text).strip()


def cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def format_ad(ad: RetrievedAd, text_limit: int) -> str:
    lines = [f"[{ad.document_id}]"]
    if ad.role_title:
        lines.append(f"Title: {ad.role_title}")
    if ad.organization:
        lines.append(f"Company: {ad.organization}")
    if ad.location:
        lines.append(f"Location: {ad.location}")
    lines.append(f"Text: {cut(clean_text(ad.text), text_limit)}")
    return "\n".join(lines)


def build_context(
    ads: list[RetrievedAd],
    max_chars_per_ad: int = MAX_CHARS_PER_AD,
    max_total_chars: int = MAX_TOTAL_CHARS,
) -> tuple[str, list[RetrievedAd]]:
    """Returns (context_text, ads_that_were_actually_included)."""
    blocks = []
    used_ads = []
    seen_ids = set()
    total = 0

    for ad in ads:
        if ad.document_id in seen_ids:
            continue

        room = max_total_chars - total
        if room < MIN_CHARS_LEFT:
            break

        # format once with the normal limit, then shrink if it doesn't fit
        block = format_ad(ad, max_chars_per_ad)
        if len(block) > room:
            overhead = len(block) - min(len(clean_text(ad.text)), max_chars_per_ad)
            text_limit = room - overhead
            if text_limit < MIN_CHARS_LEFT:
                break
            block = format_ad(ad, text_limit)

        blocks.append(block)
        used_ads.append(ad)
        seen_ids.add(ad.document_id)
        total += len(block) + 2  # +2 for the blank line between ads

    return "\n\n".join(blocks), used_ads