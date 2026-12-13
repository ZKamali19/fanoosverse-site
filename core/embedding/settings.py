"""Load settings from config.yaml, env vars and .env (no hardcoded values)."""

import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]
DEFAULT_CONFIG = PACKAGE_DIR / "config.yaml"
ENV_PREFIX = "EMBEDDING"


@dataclass(frozen=True)
class Settings:
    api_key: str
    base_url: str
    endpoint: str
    model: str
    dimension: int
    timeout_seconds: float
    max_attempts: int
    backoff_base_seconds: float
    backoff_max_seconds: float
    batch_size: int
    max_requests_per_minute: int
    max_text_chars: int
    price_per_million_tokens: float | None
    price_currency: str

    @property
    def url(self) -> str:
        return self.base_url.rstrip("/") + "/" + self.endpoint.lstrip("/")


def _cast(raw: str, default):
    """Cast an env string to the type of the yaml default."""
    if isinstance(default, bool):
        return raw.strip().lower() in ("1", "true", "yes")
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float) or default is None:
        return float(raw)
    return raw


def _value(cfg: dict, section: str, key: str):
    default = cfg[section][key]
    raw = os.getenv(f"{ENV_PREFIX}_{section}_{key}".upper())
    return default if raw in (None, "") else _cast(raw, default)


def load_settings(config_path: Path | str = DEFAULT_CONFIG) -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv(f"{ENV_PREFIX}_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            f"{ENV_PREFIX}_API_KEY is missing. Put it in the .env file in the project root."
        )

    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    return Settings(
        api_key=api_key,
        base_url=_value(cfg, "api", "base_url"),
        endpoint=_value(cfg, "api", "endpoint"),
        model=_value(cfg, "api", "model"),
        dimension=_value(cfg, "api", "dimension"),
        timeout_seconds=_value(cfg, "api", "timeout_seconds"),
        max_attempts=_value(cfg, "retry", "max_attempts"),
        backoff_base_seconds=_value(cfg, "retry", "backoff_base_seconds"),
        backoff_max_seconds=_value(cfg, "retry", "backoff_max_seconds"),
        batch_size=_value(cfg, "limits", "batch_size"),
        max_requests_per_minute=_value(cfg, "limits", "max_requests_per_minute"),
        max_text_chars=_value(cfg, "limits", "max_text_chars"),
        price_per_million_tokens=_value(cfg, "cost", "price_per_million_tokens"),
        price_currency=_value(cfg, "cost", "currency"),
    )
