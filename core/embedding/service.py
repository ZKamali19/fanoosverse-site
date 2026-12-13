"""Embed job ads from a JSONL file and write Qdrant-ready vectors to JSONL.

Each ad gets two named vectors: "structured" and "text".
Output line: {point_id, embedding_hash, vectors: {...}, payload: <ad>}.
Resume and updates: a state file stores document_id -> embedding_hash, a hash of
the two embedded texts (the input `content_hash` is optional and is not used).
Unchanged ads are skipped; ads whose texts changed are embedded again
(same point_id, so Qdrant upsert replaces the old point).
"""

import argparse
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from .text_builder import build_embedding_hash, build_full_text, build_structured_text

log = logging.getLogger("core.embedding")

# Order matters: texts are sent as [structured, text] per ad.
VECTOR_NAMES = ("structured", "text")
ID_PREFIX = "fanoos/job/"
VECTOR_DECIMALS = 6  # keeps the output file small; error is far below 1e-5


def point_id_for(document_id: str) -> str:
    """Stable Qdrant point id (UUID) derived from document_id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, ID_PREFIX + document_id))


@dataclass
class RunStats:
    read: int = 0
    invalid: int = 0
    skipped: int = 0
    embedded: int = 0
    requests: int = 0
    prompt_tokens: int = 0
    total_tokens: int = 0
    seconds: float = 0.0


class EmbeddingService:
    def __init__(self, settings, client=None):
        self.settings = settings
        if client is None:
            from .client import EmbeddingClient

            client = EmbeddingClient(settings)
        self.client = client
        # Each ad needs 2 texts per request slot.
        self.ads_per_request = max(1, settings.batch_size // len(VECTOR_NAMES))

    # ---- state ----
    @staticmethod
    def _load_state(path: Path) -> dict[str, str]:
        done: dict[str, str] = {}
        if not path.exists():
            return done
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    done[rec["document_id"]] = rec["embedding_hash"]
                except (ValueError, KeyError):
                    continue  # truncated last line after a crash
        return done

    # ---- main loop ----
    def run(self, input_path, output_path, limit: int | None = None) -> RunStats:
        input_path, output_path = Path(input_path), Path(output_path)
        state_path = output_path.with_name(output_path.name + ".state.jsonl")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        done = self._load_state(state_path)
        stats = RunStats()
        start = time.monotonic()
        batch: dict[str, dict] = {}

        with open(input_path, encoding="utf-8") as fin, open(
            output_path, "a", encoding="utf-8"
        ) as fout, open(state_path, "a", encoding="utf-8") as fstate:
            for n, line in enumerate(fin, start=1):
                if not line.strip():
                    continue
                if limit is not None and stats.read >= limit:
                    break
                stats.read += 1
                ad = self._parse(line, n)
                if ad is None:
                    stats.invalid += 1
                    continue
                if done.get(ad["document_id"]) == build_embedding_hash(ad):
                    stats.skipped += 1
                    continue
                batch[ad["document_id"]] = ad  # a later duplicate wins
                if len(batch) >= self.ads_per_request:
                    self._flush(batch, fout, fstate, done, stats)
                    batch = {}
                    stats.seconds = time.monotonic() - start
                    self._log_progress(stats)
            if batch:
                self._flush(batch, fout, fstate, done, stats)

        stats.seconds = time.monotonic() - start
        return stats

    @staticmethod
    def _parse(line: str, n: int) -> dict | None:
        try:
            ad = json.loads(line)
        except ValueError:
            log.warning("line %d: invalid JSON, skipped", n)
            return None
        if not isinstance(ad, dict) or not ad.get("document_id"):
            log.warning("line %d: missing document_id, skipped", n)
            return None
        if not build_full_text(ad) or not build_structured_text(ad):
            log.warning("line %d (%s): empty text, skipped", n, ad["document_id"])
            return None
        return ad

    def _flush(self, batch, fout, fstate, done, stats: RunStats) -> None:
        ads = list(batch.values())
        cut = getattr(self.settings, "max_text_chars", 0)
        texts: list[str] = []
        for ad in ads:
            # Very long ads are cut so one ad cannot make the API reject the batch.
            for text in (build_structured_text(ad), build_full_text(ad)):
                texts.append(text[:cut] if cut else text)

        result = self.client.embed(texts)  # raises EmbeddingError after retries
        stats.requests += 1
        stats.prompt_tokens += result.prompt_tokens or 0
        stats.total_tokens += result.total_tokens or 0

        width = len(VECTOR_NAMES)
        for i, ad in enumerate(ads):
            vectors = {
                name: [round(x, VECTOR_DECIMALS) for x in result.vectors[i * width + j]]
                for j, name in enumerate(VECTOR_NAMES)
            }
            record = {
                "point_id": point_id_for(ad["document_id"]),
                "embedding_hash": build_embedding_hash(ad),
                "vectors": vectors,
                "payload": ad,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        fout.flush()
        # State is written after the vectors: a crash in between only repeats work.
        for ad in ads:
            fstate.write(
                json.dumps(
                    {"document_id": ad["document_id"], "embedding_hash": build_embedding_hash(ad)}
                )
                + "\n"
            )
            done[ad["document_id"]] = build_embedding_hash(ad)
        fstate.flush()
        stats.embedded += len(ads)

    @staticmethod
    def _log_progress(stats: RunStats) -> None:
        log.info(
            "embedded=%d skipped=%d invalid=%d tokens=%d",
            stats.embedded, stats.skipped, stats.invalid, stats.total_tokens,
        )

    # ---- report ----
    def report(self, stats: RunStats, target_docs: int = 100_000) -> dict:
        price = self.settings.price_per_million_tokens
        report = asdict(stats)
        report["model"] = self.settings.model
        report["dimension"] = self.settings.dimension
        report["currency"] = self.settings.price_currency
        if stats.embedded:
            tokens_per_ad = stats.total_tokens / stats.embedded
            sec_per_ad = stats.seconds / stats.embedded
            report["tokens_per_ad"] = round(tokens_per_ad, 1)
            report["seconds_per_ad"] = round(sec_per_ad, 3)
            report[f"estimate_{target_docs}_ads"] = {
                "tokens": int(tokens_per_ad * target_docs),
                "hours": round(sec_per_ad * target_docs / 3600, 2),
                "cost": (
                    round(tokens_per_ad * target_docs / 1e6 * price, 2)
                    if price is not None else None
                ),
            }
            if price is not None:
                report["cost"] = round(stats.total_tokens / 1e6 * price, 2)
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Embed job ads (JSONL) for Qdrant.")
    parser.add_argument("--input", required=True, help="JobAd JSONL file")
    parser.add_argument("--output", required=True, help="output JSONL (appended, resumable)")
    parser.add_argument("--limit", type=int, default=None, help="read at most N ads")
    parser.add_argument("--target-docs", type=int, default=100_000, help="size for the estimate")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from .settings import load_settings

    service = EmbeddingService(load_settings())
    stats = service.run(args.input, args.output, limit=args.limit)
    report = service.report(stats, args.target_docs)

    stats_path = Path(args.output).with_name(Path(args.output).name + ".stats.json")
    stats_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
