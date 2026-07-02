"""
Embedder — BAAI/bge-small-en-v1.5 sentence embedding + FAISS index.
Handles both pre-computation (offline) and runtime retrieval.
"""
import logging
import numpy as np
from pathlib import Path
from typing import Optional

from src import config
from src.utils import timer

logger = logging.getLogger("redrob_ranker")


class CandidateEmbedder:
    """
    Manages sentence embedding and FAISS-based retrieval.
    
    Usage:
        embedder = CandidateEmbedder()
        
        # Pre-computation (offline)
        embeddings = embedder.embed_texts(candidate_texts)
        embedder.build_faiss_index(embeddings)
        embedder.save_index("precomputed/faiss_index.bin")
        
        # Runtime (fast)
        embedder.load_index("precomputed/faiss_index.bin")
        top_k_ids, scores = embedder.search("JD query text", top_k=500)
    """

    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.EMBEDDING_MODEL_NAME
        self.model = None
        self.index = None
        self.dimension = config.EMBEDDING_DIMENSION

    def _load_model(self):
        """Lazy-load the sentence transformer model."""
        if self.model is not None:
            return

        from sentence_transformers import SentenceTransformer
        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        logger.info(f"Model loaded. Dimension: {self.dimension}")

    @timer
    def embed_texts(self, texts: list[str], batch_size: int = None,
                    show_progress: bool = True) -> np.ndarray:
        """
        Embed a list of texts using the sentence transformer model.
        
        Args:
            texts: List of text strings to embed.
            batch_size: Batch size for encoding.
            show_progress: Whether to show a progress bar.
        
        Returns:
            np.ndarray of shape (len(texts), dimension).
        """
        self._load_model()
        batch_size = batch_size or config.EMBEDDING_BATCH_SIZE

        logger.info(f"Embedding {len(texts)} texts with batch_size={batch_size}")

        # BGE models need instruction prefix for retrieval
        if "bge" in self.model_name.lower():
            # For BGE models, we prepend instruction for better retrieval
            # Candidate texts are "passages" — no prefix needed
            # Query texts need "Represent this sentence for searching relevant passages: "
            pass

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,  # L2 normalize for cosine similarity via IP
            convert_to_numpy=True,
        )

        logger.info(f"Embeddings shape: {embeddings.shape}")
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query text (e.g., JD search query).
        For BGE models, prepends the retrieval instruction.
        """
        self._load_model()

        # BGE instruction prefix for queries
        if "bge" in self.model_name.lower():
            query = "Represent this sentence for searching relevant passages: " + query

        embedding = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embedding.astype(np.float32)

    @timer
    def build_faiss_index(self, embeddings: np.ndarray) -> None:
        """
        Build a FAISS index from pre-computed embeddings.
        Uses IndexFlatIP (inner product) since embeddings are L2-normalized,
        making IP equivalent to cosine similarity.
        """
        import faiss

        n, d = embeddings.shape
        logger.info(f"Building FAISS index: {n} vectors, {d} dimensions")

        self.index = faiss.IndexFlatIP(d)
        self.index.add(embeddings)

        logger.info(f"FAISS index built: {self.index.ntotal} vectors")

    def save_index(self, path: str | Path = None) -> None:
        """Save FAISS index to disk."""
        import faiss

        path = Path(path) if path else config.FAISS_INDEX_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))
        logger.info(f"FAISS index saved to {path}")

    def load_index(self, path: str | Path = None) -> None:
        """Load FAISS index from disk."""
        import faiss

        path = Path(path) if path else config.FAISS_INDEX_PATH
        if not path.exists():
            raise FileNotFoundError(f"FAISS index not found: {path}")

        self.index = faiss.read_index(str(path))
        logger.info(f"FAISS index loaded: {self.index.ntotal} vectors from {path}")

    def search(self, query_text: str, top_k: int = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Search the FAISS index with a query text.
        
        Args:
            query_text: The search query (e.g., JD description).
            top_k: Number of results to return.
        
        Returns:
            Tuple of (indices, scores) where indices are into the original
            candidate list and scores are cosine similarities.
        """
        if self.index is None:
            raise RuntimeError("FAISS index not loaded. Call load_index() first.")

        top_k = top_k or config.FAISS_TOP_K
        query_embedding = self.embed_query(query_text)
        scores, indices = self.index.search(query_embedding, top_k)

        return indices[0], scores[0]  # Remove batch dimension

    def search_multi_query(self, queries: list[str],
                           top_k: int = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Search with multiple query texts and merge results.
        Uses reciprocal rank fusion (RRF) to combine rankings.
        """
        if self.index is None:
            raise RuntimeError("FAISS index not loaded. Call load_index() first.")

        top_k = top_k or config.FAISS_TOP_K

        # Collect results from all queries
        all_scores = {}  # candidate_idx -> RRF score

        for query in queries:
            query_embedding = self.embed_query(query)
            scores, indices = self.index.search(query_embedding, top_k)
            indices = indices[0]
            scores_flat = scores[0]

            for rank, (idx, score) in enumerate(zip(indices, scores_flat)):
                if idx < 0:
                    continue
                # RRF: 1 / (k + rank)
                rrf_score = 1.0 / (60 + rank)
                if idx not in all_scores:
                    all_scores[idx] = {"rrf": 0.0, "max_sim": 0.0}
                all_scores[idx]["rrf"] += rrf_score
                all_scores[idx]["max_sim"] = max(all_scores[idx]["max_sim"], float(score))

        # Sort by combined score (RRF + max similarity)
        scored = [
            (idx, data["rrf"] * 0.5 + data["max_sim"] * 0.5)
            for idx, data in all_scores.items()
        ]
        scored.sort(key=lambda x: x[1], reverse=True)

        # Take top_k
        top_results = scored[:top_k]
        result_indices = np.array([r[0] for r in top_results], dtype=np.int64)
        result_scores = np.array([r[1] for r in top_results], dtype=np.float32)

        return result_indices, result_scores

    @staticmethod
    def save_embeddings(embeddings: np.ndarray, path: str | Path = None) -> None:
        """Save embeddings array to disk."""
        path = Path(path) if path else config.EMBEDDINGS_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(path), embeddings)
        logger.info(f"Embeddings saved: {embeddings.shape} to {path}")

    @staticmethod
    def load_embeddings(path: str | Path = None) -> np.ndarray:
        """Load embeddings array from disk."""
        path = Path(path) if path else config.EMBEDDINGS_PATH
        embeddings = np.load(str(path))
        logger.info(f"Embeddings loaded: {embeddings.shape} from {path}")
        return embeddings
