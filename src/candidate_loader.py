"""
Candidate Loader — Efficient streaming JSONL loader for 100K candidates.
Supports both .jsonl and .jsonl.gz formats.
"""
import gzip
import json
import logging
from pathlib import Path
from typing import Generator

from src.utils import timer

logger = logging.getLogger("redrob_ranker")


def stream_candidates(path: str | Path) -> Generator[dict, None, None]:
    """
    Stream candidates one-by-one from a JSONL or gzipped JSONL file.
    Memory-efficient: only one candidate in memory at a time.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Candidates file not found: {path}")

    opener = gzip.open if path.suffix == ".gz" else open
    mode = "rt" if path.suffix == ".gz" else "r"

    with opener(path, mode, encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                logger.warning(f"Skipping malformed line {line_num}: {e}")


@timer
def load_all_candidates(path: str | Path) -> list[dict]:
    """
    Load all candidates into memory.
    For 100K candidates (~464MB JSONL), peak memory ~2-3GB.
    """
    path = Path(path)
    candidates = []

    # Handle both .jsonl and .json (sample file) formats
    if path.suffix == ".json":
        with open(path, "r", encoding="utf-8") as f:
            candidates = json.load(f)
        logger.info(f"Loaded {len(candidates)} candidates from JSON: {path.name}")
        return candidates

    for candidate in stream_candidates(path):
        candidates.append(candidate)

    logger.info(f"Loaded {len(candidates)} candidates from {path.name}")
    return candidates


def load_candidate_ids(path: str | Path) -> list[str]:
    """Load just the candidate IDs without full profiles (for quick lookups)."""
    path = Path(path)
    ids = []
    for candidate in stream_candidates(path):
        ids.append(candidate["candidate_id"])
    return ids


def get_candidate_by_id(candidates: list[dict], candidate_id: str) -> dict | None:
    """Find a candidate by ID from a loaded list."""
    for c in candidates:
        if c["candidate_id"] == candidate_id:
            return c
    return None


def build_candidate_index(candidates: list[dict]) -> dict[str, int]:
    """Build a mapping from candidate_id to list index for O(1) lookup."""
    return {c["candidate_id"]: i for i, c in enumerate(candidates)}
