#!/usr/bin/env python3
"""
Pre-computation Script — Run once offline to build all artifacts.
Generates: embeddings, FAISS index, features, honeypot flags, reasoning cache.

Usage:
    python precompute.py --candidates ./candidates.jsonl --output-dir ./precomputed/
    python precompute.py --candidates ./sample_candidates.json --output-dir ./precomputed/  # Quick test
"""
import argparse
import logging
import sys
import time
import json
import numpy as np
import pandas as pd
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import config
from src.utils import setup_logging, save_json, timer
from src.candidate_loader import load_all_candidates, build_candidate_index
from src.jd_parser import parse_jd, JDRequirements
from src.feature_engineer import extract_all_features
from src.honeypot_detector import detect_all_honeypots
from src.text_builder import build_all_candidate_texts
from src.embedder import CandidateEmbedder
from src.scorer import score_all_candidates
from src.reasoning_generator import generate_all_reasoning

logger = logging.getLogger("redrob_ranker")


@timer
def run_precomputation(candidates_path: str,
                       output_dir: str,
                       jd_path: str = None,
                       use_openai: bool = True,
                       skip_reasoning: bool = False,
                       skip_embeddings: bool = False) -> None:
    """
    Full pre-computation pipeline.
    
    Steps:
        1. Parse JD (LangChain + OpenAI)
        2. Load all candidates
        3. Extract features
        4. Detect honeypots
        5. Build text docs and embeddings
        6. Build FAISS index
        7. Quick-score to find top candidates
        8. Generate reasoning for top candidates
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Override config paths
    config.PRECOMPUTED_DIR = output_dir
    config.JD_REQUIREMENTS_PATH = output_dir / "jd_requirements.json"
    config.EMBEDDINGS_PATH = output_dir / "embeddings.npy"
    config.FAISS_INDEX_PATH = output_dir / "faiss_index.bin"
    config.FEATURES_PATH = output_dir / "features.parquet"
    config.CANDIDATE_IDS_PATH = output_dir / "candidate_ids.json"
    config.HONEYPOT_FLAGS_PATH = output_dir / "honeypot_flags.json"
    config.REASONING_CACHE_PATH = output_dir / "reasoning_cache.json"

    total_start = time.perf_counter()

    # ---- Step 1: Parse JD ----
    logger.info("=" * 60)
    logger.info("Step 1: Parsing Job Description")
    logger.info("=" * 60)
    jd_requirements = parse_jd(
        jd_path=jd_path or config.JOB_DESCRIPTION_DOCX,
        use_llm=use_openai,
        force_reparse=True,
    )
    logger.info(f"Must-have skills: {len(jd_requirements.must_have_skills)}")
    logger.info(f"Nice-to-have skills: {len(jd_requirements.nice_to_have_skills)}")
    logger.info(f"Disqualifiers: {len(jd_requirements.disqualifiers)}")

    # ---- Step 2: Load Candidates ----
    logger.info("=" * 60)
    logger.info("Step 2: Loading Candidates")
    logger.info("=" * 60)
    candidates = load_all_candidates(candidates_path)
    candidate_ids = [c["candidate_id"] for c in candidates]
    save_json(candidate_ids, config.CANDIDATE_IDS_PATH)
    logger.info(f"Saved {len(candidate_ids)} candidate IDs")

    # ---- Step 3: Extract Features ----
    logger.info("=" * 60)
    logger.info("Step 3: Extracting Features")
    logger.info("=" * 60)
    features_list = extract_all_features(candidates)

    # Save as parquet
    df = pd.DataFrame(features_list)
    df.to_parquet(config.FEATURES_PATH, index=False)
    logger.info(f"Features saved: {df.shape} to {config.FEATURES_PATH}")

    # ---- Step 4: Detect Honeypots ----
    logger.info("=" * 60)
    logger.info("Step 4: Detecting Honeypots")
    logger.info("=" * 60)
    honeypot_results = detect_all_honeypots(candidates)
    save_json(honeypot_results, config.HONEYPOT_FLAGS_PATH)

    honeypot_ids = {
        cid for cid, data in honeypot_results.items()
        if data.get("is_honeypot", False)
    }
    logger.info(f"Honeypots detected: {len(honeypot_ids)}")
    if honeypot_ids:
        sample = list(honeypot_ids)[:5]
        logger.info(f"Sample honeypot IDs: {sample}")

    # ---- Step 5: Build Embeddings ----
    if not skip_embeddings:
        logger.info("=" * 60)
        logger.info("Step 5: Building Embeddings")
        logger.info("=" * 60)
        texts = build_all_candidate_texts(candidates)
        logger.info(f"Text documents built: {len(texts)}")
        logger.info(f"Avg text length: {sum(len(t) for t in texts) / len(texts):.0f} chars")

        embedder = CandidateEmbedder()
        embeddings = embedder.embed_texts(texts)
        CandidateEmbedder.save_embeddings(embeddings, config.EMBEDDINGS_PATH)

        # ---- Step 6: Build FAISS Index ----
        logger.info("=" * 60)
        logger.info("Step 6: Building FAISS Index")
        logger.info("=" * 60)
        embedder.build_faiss_index(embeddings)
        embedder.save_index(config.FAISS_INDEX_PATH)
    else:
        logger.info("Skipping embedding generation (--skip-embeddings)")
        embedder = CandidateEmbedder()
        if config.FAISS_INDEX_PATH.exists():
            embedder.load_index(config.FAISS_INDEX_PATH)

    # ---- Step 7: Quick Score for Reasoning Candidates ----
    logger.info("=" * 60)
    logger.info("Step 7: Quick Scoring for Reasoning Candidates")
    logger.info("=" * 60)

    # Retrieve top candidates via semantic search
    queries = jd_requirements.key_phrases_for_embedding
    if embedder.index is not None:
        indices, scores = embedder.search_multi_query(queries, top_k=config.REASONING_TOP_N)

        semantic_scores = {}
        for idx, score in zip(indices, scores):
            idx = int(idx)
            if 0 <= idx < len(candidate_ids):
                semantic_scores[candidate_ids[idx]] = float(score)

        # Score retrieved candidates
        retrieved_features = [f for f in features_list if f.get("candidate_id") in semantic_scores]
        scored = score_all_candidates(retrieved_features, semantic_scores, honeypot_ids)

        # Add rank
        for i, entry in enumerate(scored):
            entry["rank"] = i + 1
    else:
        scored = []
        logger.warning("No FAISS index available for scoring")

    # ---- Step 8: Generate Reasoning ----
    if not skip_reasoning and scored:
        logger.info("=" * 60)
        logger.info("Step 8: Generating Reasoning")
        logger.info("=" * 60)

        reasoning = generate_all_reasoning(
            candidates=candidates,
            score_results=scored[:config.REASONING_TOP_N],
            jd_title=jd_requirements.title,
            use_openai=use_openai,
            max_candidates=config.REASONING_TOP_N,
        )
        save_json(reasoning, config.REASONING_CACHE_PATH)
    else:
        logger.info("Skipping reasoning generation")

    # ---- Summary ----
    total_elapsed = time.perf_counter() - total_start
    logger.info("=" * 60)
    logger.info("Pre-computation Complete!")
    logger.info("=" * 60)
    logger.info(f"Total time: {total_elapsed:.1f}s ({total_elapsed / 60:.1f} min)")
    logger.info(f"Output directory: {output_dir}")
    logger.info("Artifacts generated:")
    for f in sorted(output_dir.iterdir()):
        size_mb = f.stat().st_size / (1024 * 1024)
        logger.info(f"  {f.name}: {size_mb:.1f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="Pre-compute artifacts for the ranking pipeline"
    )
    parser.add_argument(
        "--candidates", "-c",
        default=str(config.CANDIDATES_JSONL),
        help="Path to candidates.jsonl or sample_candidates.json",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default=str(config.PRECOMPUTED_DIR),
        help="Directory for pre-computed artifacts",
    )
    parser.add_argument(
        "--jd-path",
        default=None,
        help="Path to job_description.docx (default: auto-detect)",
    )
    parser.add_argument(
        "--no-openai",
        action="store_true",
        help="Skip OpenAI calls (use hardcoded JD + rule-based reasoning)",
    )
    parser.add_argument(
        "--skip-reasoning",
        action="store_true",
        help="Skip reasoning generation (faster precompute)",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip embedding generation (use existing embeddings)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )

    args = parser.parse_args()
    setup_logging(args.log_level)

    run_precomputation(
        candidates_path=args.candidates,
        output_dir=args.output_dir,
        jd_path=args.jd_path,
        use_openai=not args.no_openai,
        skip_reasoning=args.skip_reasoning,
        skip_embeddings=args.skip_embeddings,
    )


if __name__ == "__main__":
    main()
