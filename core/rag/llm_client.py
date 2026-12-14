"""
Module: llm_client.py
Description: AvalAI (OpenAI-compatible) chat call with timeout, retry on temporary errors and typed errors.
"""
import os
import random
import time
from pathlib import Path

import openai
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

load_dotenv(Path(__file__).resolve().parent / ".env")


class LLMError(Exception):
    # kind is one of: timeout, unavailable, bad_response, auth
    def __init__(self, message: str, kind: str):
        super().__init__(message)
        self.kind = kind


class LLMResult(BaseModel):
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None


def _settings() -> dict:
    return {
        "api_key": os.getenv("RAG_LLM_API_KEY", "").strip(),
        "base_url": os.getenv("RAG_LLM_BASE_URL", "https://api.avalai.ir/v1"),
        "model": os.getenv("RAG_LLM_MODEL", "gpt-4o-mini"),
        "timeout": float(os.getenv("RAG_LLM_TIMEOUT", "30")),
        "max_retries": int(os.getenv("RAG_LLM_MAX_RETRIES", "3")),
        "max_tokens": int(os.getenv("RAG_LLM_MAX_TOKENS", "800")),
    }


def call_llm(system_prompt: str, user_prompt: str) -> LLMResult:
    s = _settings()
    if not s["api_key"]:
        raise LLMError("RAG_LLM_API_KEY is not set", "auth")

    # max_retries=0 because we do the retrying ourselves below
    client = OpenAI(
        api_key=s["api_key"],
        base_url=s["base_url"],
        timeout=s["timeout"],
        max_retries=0,
    )

    attempts = s["max_retries"] + 1
    last_error = None

    for attempt in range(attempts):
        try:
            resp = client.chat.completions.create(
                model=s["model"],
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=s["max_tokens"],
                response_format={"type": "json_object"},
            )
            return _read_response(resp)

        except openai.APITimeoutError as e:
            last_error = LLMError(f"timeout: {e}", "timeout")
        except (openai.APIConnectionError, openai.RateLimitError, openai.InternalServerError) as e:
            last_error = LLMError(f"{type(e).__name__}: {e}", "unavailable")
        except openai.APIStatusError as e:
            # other 4xx errors (bad key, bad request): retrying will not help
            kind = "auth" if e.status_code in (401, 402, 403) else "bad_response"
            raise LLMError(f"HTTP {e.status_code}: {e}", kind) from e

        if attempt < attempts - 1:
            wait = 2 ** attempt + random.random()  # about 1s, 2s, 4s
            time.sleep(wait)

    raise last_error


def _read_response(resp) -> LLMResult:
    choice = resp.choices[0]
    if choice.finish_reason == "length":
        raise LLMError("answer was cut off (max_tokens too small)", "bad_response")
    if not choice.message.content:
        raise LLMError("empty answer from the model", "bad_response")

    usage = resp.usage
    return LLMResult(
        text=choice.message.content,
        input_tokens=(usage.prompt_tokens or 0) if usage else 0,
        output_tokens=(usage.completion_tokens or 0) if usage else 0,
        cost_usd=_read_cost(resp),
    )

def _read_cost(resp):
    # AvalAI adds estimated_cost = {"unit": "<cost in USD>", "irt": <toman>, ...} to every answer
    cost = getattr(resp, "estimated_cost", None)
    if isinstance(cost, dict):
        try:
            return float(cost.get("unit"))
        except (TypeError, ValueError):
            return None
    return None
