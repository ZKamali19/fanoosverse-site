"""
Module: prompt_loader.py
Description: Loads prompt files from core/rag/prompts, so no prompt text lives in the code.
"""
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

_cache: dict[str, str] = {}


def load_prompt(filename: str) -> str:
    if filename not in _cache:
        path = PROMPTS_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"prompt file not found: {path}")
        _cache[filename] = path.read_text(encoding="utf-8").strip()
    return _cache[filename]


def build_user_prompt(context: str, question: str) -> str:
    template = load_prompt("user_template.md")
    # replace() instead of format(), because ad texts may contain curly braces
    return template.replace("{context}", context).replace("{question}", question)