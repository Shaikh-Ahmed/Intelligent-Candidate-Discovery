#!/usr/bin/env python3
"""
CLI Runner — Produces submission.csv from pre-computed artifacts.
Must complete within 5 minutes on CPU with 16GB RAM, no network.

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv
"""
import argparse
import logging
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from src.utils import setup_logging
from src.ranker import CandidateRanker

logger = logging.getLogger("redrob_ranker")


def main():
    parser = argparse.ArgumentParser(
        description="Rank candidates and produce submission CSV"
    )
    parser.add_argument(
        "--candidates", "-c",
        default=str(config.CANDIDATES_JSONL),
        help="Path to candidates.jsonl (used for validation, not re-processing)",
    )
    parser.add_argument(
        "--out", "-o",
        default="submission.csv",
        help="Output path for submission CSV",
    )
    parser.add_argument(
        "--precomputed-dir", "-p",
        default=str(config.PRECOMPUTED_DIR),
        help="Directory containing pre-computed artifacts",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=100,
        help="Number of candidates to rank (default: 100)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )

    args = parser.parse_args()
    setup_logging(args.log_level)

    start_time = time.perf_counter()

    logger.info("=" * 60)
    logger.info("Intelligent Candidate Ranking — Submission Generator")
    logger.info("=" * 60)
    logger.info(f"Candidates: {args.candidates}")
    logger.info(f"Output: {args.out}")
    logger.info(f"Precomputed dir: {args.precomputed_dir}")

    # Initialize and run
    ranker = CandidateRanker(precomputed_dir=args.precomputed_dir)
    ranker.load_precomputed()

    ranked = ranker.rank_candidates(top_k=args.top_k)
    ranker.generate_csv(ranked, args.out)

    elapsed = time.perf_counter() - start_time

    # Summary
    logger.info("=" * 60)
    logger.info("Ranking Complete!")
    logger.info("=" * 60)
    logger.info(f"Total runtime: {elapsed:.2f}s ({elapsed / 60:.2f} min)")
    logger.info(f"Output: {args.out}")
    logger.info(f"Top 5 candidates:")
    for entry in ranked[:5]:
        logger.info(
            f"  #{entry['rank']}: {entry['candidate_id']} "
            f"(score={entry['final_score']:.4f})"
        )

    if elapsed > 300:
        logger.warning(f"WARNING: Runtime {elapsed:.0f}s exceeds 5-minute constraint!")
    else:
        logger.info(f"OK: Runtime within 5-minute constraint ({elapsed:.0f}s / 300s)")

    # Run built-in validation
    _validate_output(args.out, ranked)


def _validate_output(csv_path: str, ranked: list[dict]) -> None:
    """Quick validation of the output CSV."""
    errors = []

    # Check row count
    if len(ranked) != 100:
        errors.append(f"Expected 100 rows, got {len(ranked)}")

    # Check unique IDs
    ids = [r["candidate_id"] for r in ranked]
    if len(ids) != len(set(ids)):
        errors.append("Duplicate candidate IDs found")

    # Check ranks are 1-100
    ranks = {r["rank"] for r in ranked}
    expected_ranks = set(range(1, 101))
    if ranks != expected_ranks:
        missing = expected_ranks - ranks
        extra = ranks - expected_ranks
        if missing:
            errors.append(f"Missing ranks: {sorted(missing)}")
        if extra:
            errors.append(f"Extra ranks: {sorted(extra)}")

    # Check score ordering
    for i in range(len(ranked) - 1):
        s1 = float(f"{ranked[i]['final_score']:.4f}")
        s2 = float(f"{ranked[i + 1]['final_score']:.4f}")
        if s1 < s2:
            errors.append(
                f"Score not non-increasing: rank {ranked[i]['rank']} "
                f"({s1}) < rank {ranked[i + 1]['rank']} "
                f"({s2})"
            )
            break

    if errors:
        logger.error("Validation FAILED:")
        for e in errors:
            logger.error(f"  - {e}")
    else:
        logger.info("OK: Output validation passed")


if __name__ == "__main__":
    main()
