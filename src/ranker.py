"""
Ranker Orchestrator — Coordinates the full ranking pipeline.
Retrieval → Feature scoring → Re-ranking → Top-100 selection.
"""
import logging
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any, Optional

from src import config
from src.candidate_loader import load_all_candidates, build_candidate_index
from src.jd_parser import parse_jd, JDRequirements
from src.embedder import CandidateEmbedder
from src.scorer import score_candidate, score_all_candidates
from src.utils import load_json, save_json, timer

logger = logging.getLogger("redrob_ranker")


class CandidateRanker:
    """
    Orchestrates the full ranking pipeline using pre-computed artifacts.
    
    Designed to run within the 5-minute, 16GB, CPU-only constraint.
    All heavy computation is done in pre-computation phase.
    """

    def __init__(self, precomputed_dir: str | Path = None):
        self.precomputed_dir = Path(precomputed_dir) if precomputed_dir else config.PRECOMPUTED_DIR
        self.embedder = CandidateEmbedder()
        self.jd_requirements: Optional[JDRequirements] = None
        self.candidate_ids: list[str] = []
        self.features_df: Optional[pd.DataFrame] = None
        self.honeypot_ids: set[str] = set()
        self.reasoning_cache: dict[str, str] = {}

    @timer
    def load_precomputed(self) -> None:
        """Load all pre-computed artifacts from disk."""
        # Load JD requirements
        jd_path = self.precomputed_dir / "jd_requirements.json"
        if jd_path.exists():
            self.jd_requirements = JDRequirements.from_dict(load_json(jd_path))
            logger.info("JD requirements loaded")
        else:
            logger.warning("JD requirements not found, using defaults")
            self.jd_requirements = JDRequirements()

        # Load candidate IDs
        ids_path = self.precomputed_dir / "candidate_ids.json"
        if ids_path.exists():
            self.candidate_ids = load_json(ids_path)
            logger.info(f"Candidate IDs loaded: {len(self.candidate_ids)}")

        # Load FAISS index
        faiss_path = self.precomputed_dir / "faiss_index.bin"
        if faiss_path.exists():
            self.embedder.load_index(faiss_path)

        # Load features
        features_path = self.precomputed_dir / "features.parquet"
        if features_path.exists():
            self.features_df = pd.read_parquet(features_path)
            logger.info(f"Features loaded: {len(self.features_df)} rows")

        # Load honeypot flags
        hp_path = self.precomputed_dir / "honeypot_flags.json"
        if hp_path.exists():
            hp_data = load_json(hp_path)
            self.honeypot_ids = {
                cid for cid, data in hp_data.items()
                if data.get("is_honeypot", False)
            }
            logger.info(f"Honeypot IDs loaded: {len(self.honeypot_ids)} honeypots")

        # Load reasoning cache
        reasoning_path = self.precomputed_dir / "reasoning_cache.json"
        if reasoning_path.exists():
            self.reasoning_cache = load_json(reasoning_path)
            logger.info(f"Reasoning cache loaded: {len(self.reasoning_cache)} entries")

    @timer
    def retrieve_candidates(self, top_k: int = None) -> tuple[list[str], dict[str, float]]:
        """
        Retrieve top candidates using multi-query semantic search.
        
        Returns:
            Tuple of (candidate_ids, semantic_scores_dict)
        """
        top_k = top_k or config.FAISS_TOP_K

        if not self.jd_requirements:
            raise RuntimeError("JD requirements not loaded")

        # Use multiple search queries from JD for better coverage
        queries = self.jd_requirements.key_phrases_for_embedding

        if len(queries) > 1:
            indices, scores = self.embedder.search_multi_query(queries, top_k=top_k)
        else:
            indices, scores = self.embedder.search(queries[0], top_k=top_k)

        # Map indices to candidate IDs
        retrieved_ids = []
        semantic_scores = {}
        for idx, score in zip(indices, scores):
            idx = int(idx)
            if 0 <= idx < len(self.candidate_ids):
                cid = self.candidate_ids[idx]
                retrieved_ids.append(cid)
                semantic_scores[cid] = float(score)

        logger.info(
            f"Retrieved {len(retrieved_ids)} candidates via semantic search. "
            f"Score range: [{min(scores):.4f}, {max(scores):.4f}]"
        )

        return retrieved_ids, semantic_scores

    @timer
    def rank_candidates(self, top_k: int = None) -> list[dict]:
        """
        Full ranking pipeline: retrieve → score → rank → top-K.
        
        Returns:
            List of top-K ranked candidates with scores and reasoning.
        """
        top_k = top_k or config.TOP_K_OUTPUT

        # Step 1: Semantic retrieval
        retrieved_ids, semantic_scores = self.retrieve_candidates()

        # Step 2: Get features for retrieved candidates
        if self.features_df is not None:
            retrieved_features = self.features_df[
                self.features_df["candidate_id"].isin(retrieved_ids)
            ].to_dict("records")
        else:
            logger.warning("No features loaded, using empty features")
            retrieved_features = [{"candidate_id": cid} for cid in retrieved_ids]

        # Step 3: Score all retrieved candidates
        scored = score_all_candidates(
            retrieved_features,
            semantic_scores,
            self.honeypot_ids,
        )

        # Step 4: Filter out honeypots and take top-K
        ranked = [s for s in scored if not s.get("is_honeypot", False)]
        ranked = ranked[:top_k]

        # Step 5: Assign ranks and merge reasoning
        for i, entry in enumerate(ranked):
            entry["rank"] = i + 1
            cid = entry["candidate_id"]
            entry["reasoning"] = self.reasoning_cache.get(cid, "")

        logger.info(
            f"Ranking complete: {len(ranked)} candidates. "
            f"Rank 1 score: {ranked[0]['final_score']:.4f}, "
            f"Rank {len(ranked)} score: {ranked[-1]['final_score']:.4f}"
        )

        return ranked

    def generate_csv(self, ranked: list[dict], output_path: str | Path) -> None:
        """
        Generate the submission CSV from ranked results.
        Format: candidate_id, rank, score, reasoning
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8", newline="") as f:
            f.write("candidate_id,rank,score,reasoning\n")
            for entry in ranked:
                cid = entry["candidate_id"]
                rank = entry["rank"]
                score = entry["final_score"]
                reasoning = entry.get("reasoning", "").replace('"', "'").replace("\n", " ")
                f.write(f'{cid},{rank},{score:.4f},"{reasoning}"\n')

        logger.info(f"Submission CSV written to {output_path}")


@timer
def run_ranking_pipeline(candidates_path: str | Path,
                         output_path: str | Path,
                         precomputed_dir: str | Path = None) -> list[dict]:
    """
    Full end-to-end ranking pipeline.
    Entry point for both CLI and Streamlit.
    """
    ranker = CandidateRanker(precomputed_dir=precomputed_dir)
    ranker.load_precomputed()
    ranked = ranker.rank_candidates()
    ranker.generate_csv(ranked, output_path)
    return ranked
