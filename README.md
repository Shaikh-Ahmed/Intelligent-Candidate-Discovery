# Intelligent Candidate Discovery & Ranking System

> **Redrob Hackathon — Data & AI Challenge**  
> AI-powered candidate ranking engine for the Senior AI Engineer role.

**🔥 Live Demo (Sandbox):** [HuggingFace Spaces Dashboard](https://huggingface.co/spaces/itsfaiz/INDIA-RUNS-HACKATHON)

## 🏗️ Architecture

```
┌────────────────────────────────────────────────────────┐
│  Phase 1: Pre-computation (offline, one-time)          │
│                                                        │
│  JD (docx) ──► JD Parser (LangChain+OpenAI)           │
│                     └──► jd_requirements.json          │
│                                                        │
│  100K Candidates ──► Feature Engineer ──► features.parquet
│                  ├──► Honeypot Detector ──► honeypot_flags.json
│                  ├──► Text Builder ──► Embedder (BGE-small)
│                  │         └──► FAISS Index + embeddings.npy
│                  └──► Reasoning Generator (OpenAI)     │
│                           └──► reasoning_cache.json    │
└────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────┐
│  Phase 2: Ranking (≤5 min, CPU-only, no network)       │
│                                                        │
│  Load pre-computed artifacts                           │
│       └──► FAISS semantic retrieval (top 500)          │
│              └──► Multi-signal re-ranking              │
│                     └──► Honeypot exclusion             │
│                            └──► Top 100 + reasoning    │
│                                   └──► submission.csv  │
└────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up Environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Pre-compute Artifacts (run once)

```bash
# Full pre-computation with 100K candidates
python precompute.py --candidates ./candidates.jsonl --output-dir ./precomputed/

# Quick test with sample data (50 candidates)
python precompute.py --candidates ./sample_candidates.json --output-dir ./precomputed/

# Without OpenAI (uses hardcoded JD + rule-based reasoning)
python precompute.py --candidates ./candidates.jsonl --no-openai
```

### 4. Generate Submission

```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

### 5. Validate

```bash
python validate_submission.py submission.csv
```

### 6. Run Streamlit Dashboard

```bash
streamlit run app.py
```

## 📊 Scoring System

The ranking engine combines **7 signal dimensions**:

| Signal | Weight | Description |
|--------|--------|-------------|
| Semantic Similarity | 30% | FAISS cosine similarity (BGE-small embeddings) |
| Skill Fit | 25% | Must-have & nice-to-have skill matching |
| Career Quality | 20% | AI/ML titles, product-company experience, production ML |
| Experience Fit | 10% | Gaussian around 5-9 year ideal band |
| Location | 5% | India + Tier-1 city preference |
| Education | 5% | Degree level + CS field + institution tier |
| Behavioral | 5% | 23 Redrob signals (response rate, recency, etc.) |

### Disqualifier Penalties

Applied multiplicatively based on JD's explicit "do NOT want" section:
- Honeypot detected → excluded (score = 0)
- Pure research career → ×0.15
- Consulting-only career → ×0.20
- CV/Speech/Robotics without NLP → ×0.20
- No recent production code → ×0.30
- Title-chaser → ×0.40

### Honeypot Detection

Rule-based detection of ~80 impossible profiles:
- Experience math mismatches
- Expert proficiency with 0 months duration
- Impossible career date math
- Assessment score contradictions

## 🛠️ Tech Stack

- **Python 3.11+** — Core language
- **Sentence Transformers** — `BAAI/bge-small-en-v1.5` for embeddings
- **FAISS** — Vector similarity search
- **LangChain + OpenAI** — JD parsing + reasoning generation (pre-computation only)
- **Streamlit** — Interactive dashboard UI
- **Pandas / NumPy** — Data processing

## 📁 Project Structure

```
├── src/
│   ├── config.py              # All constants and tunable parameters
│   ├── jd_parser.py           # Job description parsing (LangChain + OpenAI)
│   ├── candidate_loader.py    # Efficient JSONL streaming loader
│   ├── feature_engineer.py    # Numerical feature extraction
│   ├── text_builder.py        # Semantic text document builder
│   ├── embedder.py            # BGE embeddings + FAISS index
│   ├── honeypot_detector.py   # Impossible profile detection
│   ├── scorer.py              # Multi-signal scoring engine
│   ├── ranker.py              # Pipeline orchestrator
│   ├── reasoning_generator.py # Per-candidate reasoning (OpenAI + fallback)
│   └── utils.py               # Shared utilities
├── app.py                     # Streamlit dashboard
├── rank.py                    # CLI submission generator
├── precompute.py              # Offline pre-computation script
├── requirements.txt           # Python dependencies
├── Dockerfile                 # HuggingFace Spaces deployment
└── submission_metadata.yaml   # Hackathon metadata
```

## ⏱️ Performance

| Metric | Value |
|--------|-------|
| Pre-computation time | ~15-30 min (100K candidates) |
| Ranking time | ~60-90 seconds |
| Peak memory | ~4 GB |
| FAISS index size | ~150 MB |
| Compute | CPU-only |

## 📝 License

Built for the INDIA RUNS Hackathon on Hack 2 Skill — Data & AI Challenge.
