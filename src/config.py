"""
Configuration module — all constants, weights, thresholds, and model paths.
Single source of truth for tunable parameters.
"""
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT
PRECOMPUTED_DIR = PROJECT_ROOT / "precomputed"
PRECOMPUTED_DIR.mkdir(exist_ok=True)

CANDIDATES_JSONL = DATA_DIR / "candidates.jsonl"
JOB_DESCRIPTION_DOCX = DATA_DIR / "job_description.docx"
SAMPLE_CANDIDATES_JSON = DATA_DIR / "sample_candidates.json"

# Pre-computed artifact paths
JD_REQUIREMENTS_PATH = PRECOMPUTED_DIR / "jd_requirements.json"
EMBEDDINGS_PATH = PRECOMPUTED_DIR / "embeddings.npy"
FAISS_INDEX_PATH = PRECOMPUTED_DIR / "faiss_index.bin"
FEATURES_PATH = PRECOMPUTED_DIR / "features.parquet"
CANDIDATE_IDS_PATH = PRECOMPUTED_DIR / "candidate_ids.json"
HONEYPOT_FLAGS_PATH = PRECOMPUTED_DIR / "honeypot_flags.json"
REASONING_CACHE_PATH = PRECOMPUTED_DIR / "reasoning_cache.json"

# ---------------------------------------------------------------------------
# Embedding Model
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384
EMBEDDING_BATCH_SIZE = 256  # Batch size for encoding

# ---------------------------------------------------------------------------
# FAISS Retrieval
# ---------------------------------------------------------------------------
FAISS_TOP_K = 500  # Number of candidates to retrieve from FAISS

# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL_REASONING = "gpt-4o-mini"
OPENAI_MODEL_JD_PARSE = "gpt-4o-mini"
OPENAI_MAX_TOKENS_REASONING = 150
OPENAI_TEMPERATURE_REASONING = 0.3

# ---------------------------------------------------------------------------
# Scoring Weights (sum = 1.0)
# ---------------------------------------------------------------------------
WEIGHT_SEMANTIC = 0.30
WEIGHT_SKILL_FIT = 0.25
WEIGHT_CAREER_QUALITY = 0.20
WEIGHT_EXPERIENCE_FIT = 0.10
WEIGHT_LOCATION = 0.05
WEIGHT_EDUCATION = 0.05
WEIGHT_BEHAVIORAL = 0.05

# ---------------------------------------------------------------------------
# Behavioral Signal Weights (sum = 1.0)
# ---------------------------------------------------------------------------
BEH_WEIGHT_RESPONSE_RATE = 0.25
BEH_WEIGHT_RECENCY = 0.20
BEH_WEIGHT_OPEN_TO_WORK = 0.15
BEH_WEIGHT_NOTICE_PERIOD = 0.10
BEH_WEIGHT_INTERVIEW_COMPLETION = 0.10
BEH_WEIGHT_GITHUB = 0.10
BEH_WEIGHT_PROFILE_COMPLETENESS = 0.05
BEH_WEIGHT_VERIFICATION = 0.05

# Behavioral modifier range
BEH_MODIFIER_MIN = 0.5
BEH_MODIFIER_MAX = 1.2

# ---------------------------------------------------------------------------
# Disqualifier Penalties
# ---------------------------------------------------------------------------
PENALTY_HONEYPOT = 0.0           # Complete exclusion
PENALTY_PURE_RESEARCH = 0.15
PENALTY_CONSULTING_ONLY = 0.20
PENALTY_CV_SPEECH_ROBOTICS = 0.20
PENALTY_NO_RECENT_CODE = 0.30
PENALTY_TITLE_CHASER = 0.40
PENALTY_LANGCHAIN_ONLY = 0.30

# ---------------------------------------------------------------------------
# Experience Band
# ---------------------------------------------------------------------------
EXPERIENCE_IDEAL_MIN = 5.0
EXPERIENCE_IDEAL_MAX = 9.0
EXPERIENCE_HARD_MIN = 2.0
EXPERIENCE_HARD_MAX = 18.0

# ---------------------------------------------------------------------------
# Skill Matching
# ---------------------------------------------------------------------------
# Must-have skill categories (semantic groups, not exact keywords)
MUST_HAVE_SKILL_GROUPS = {
    "embeddings": [
        "embeddings", "sentence-transformers", "sentence transformers",
        "openai embeddings", "bge", "e5", "text embeddings",
        "word2vec", "fasttext", "embedding", "dense retrieval",
    ],
    "vector_databases": [
        "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
        "elasticsearch", "faiss", "vector database", "vector search",
        "hybrid search", "vector db", "chromadb", "chroma",
    ],
    "python": [
        "python", "pytorch", "tensorflow", "numpy", "pandas",
        "scikit-learn", "sklearn",
    ],
    "ranking_evaluation": [
        "ndcg", "mrr", "map", "ranking", "evaluation",
        "a/b testing", "ab testing", "information retrieval",
        "search relevance", "learning to rank", "reranking",
        "re-ranking", "recommendation system", "recommender",
    ],
    "ml_production": [
        "machine learning", "deep learning", "ml", "ai",
        "nlp", "natural language processing", "text classification",
        "ner", "transformers", "bert", "gpt", "llm",
        "large language model", "rag", "retrieval augmented",
        "fine-tuning", "model deployment", "mlops",
    ],
}

NICE_TO_HAVE_SKILL_GROUPS = {
    "llm_finetuning": [
        "lora", "qlora", "peft", "fine-tuning", "fine tuning",
        "instruction tuning", "rlhf", "dpo",
    ],
    "learning_to_rank": [
        "xgboost", "lightgbm", "gradient boosting", "learning to rank",
        "lambdamart", "ranknet",
    ],
    "hr_tech": [
        "hr tech", "recruiting", "recruitment", "talent",
        "ats", "applicant tracking", "hiring",
    ],
    "distributed_systems": [
        "distributed systems", "kubernetes", "docker", "kafka",
        "spark", "ray", "dask", "scaling", "microservices",
    ],
    "open_source": [
        "open source", "github", "open-source", "oss",
        "contributor", "maintainer",
    ],
}

# Consulting companies (from JD disqualifiers)
CONSULTING_COMPANIES = {
    "tcs", "tata consultancy services", "infosys", "wipro",
    "accenture", "cognizant", "capgemini", "hcl", "hcl technologies",
    "tech mahindra", "mindtree", "mphasis", "l&t infotech",
    "ltimindtree", "hexaware", "zensar", "cyient",
}

# AI/ML relevant titles
AI_ML_TITLES = [
    "ai engineer", "ml engineer", "machine learning",
    "data scientist", "research engineer", "nlp engineer",
    "deep learning", "applied scientist", "ai/ml",
    "search engineer", "ranking engineer", "recommendation",
    "retrieval engineer", "applied ml",
]

# Non-relevant primary expertise (from JD)
NON_RELEVANT_PRIMARY = [
    "computer vision", "cv engineer", "image processing",
    "speech", "speech recognition", "asr", "tts",
    "robotics", "robot", "autonomous", "self-driving",
]

# Indian Tier-1 cities (preferred locations from JD)
PREFERRED_CITIES = [
    "pune", "noida", "hyderabad", "mumbai", "delhi",
    "bangalore", "bengaluru", "gurgaon", "gurugram",
    "chennai", "kolkata", "new delhi",
]

PREFERRED_COUNTRY = "india"

# ---------------------------------------------------------------------------
# Reasoning Generation
# ---------------------------------------------------------------------------
REASONING_TOP_N = 500  # Pre-generate reasoning for top N candidates
REASONING_BATCH_SIZE = 20  # Batch size for OpenAI calls

# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
TOP_K_OUTPUT = 100  # Final number of candidates in submission
